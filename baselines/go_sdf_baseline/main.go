// Go GC-based Sensing Data Function (SDF) baseline for GlintSDF evaluation.
//
// Replays the exact binary `GLINTSDF` CIR trace across 1, 2, 4, 8 cells using
// idiomatic Go goroutines, buffered channels, heap-allocated complex slices,
// and Go's garbage collector — reporting E2E P50/P99/P99.9 latency, stage
// breakdown, F1, and Go runtime GC pause statistics (`runtime.MemStats`).
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/cmplx"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	numRangeBins   = 64
	numDopplerBins = 32
)

type traceHeader struct {
	Magic            [8]byte
	Version          uint32
	NumCells         uint32
	NumCpis          uint32
	NumRangeBins     uint32
	NumDopplerBins   uint32
	CarrierFreqGHz   float32
	BandwidthMHz     float32
	SymbolDurationUs float32
}

type groundTruth struct {
	CpiIdx            uint32
	TargetClass       uint8
	Pad               [3]byte
	PosXM             float32
	PosYM             float32
	VelXMps           float32
	VelYMps           float32
	RangeFromOriginM  float32
	RadialVelocityMps float32
}

type radioFrame struct {
	Kind      uint8
	CellID    uint16
	FrameSeq  uint32
	IngressNs int64
	Payload   []byte
	Taps      []complex64
}

type latencyStatsUs struct {
	P50Us  float64 `json:"p50_us"`
	P99Us  float64 `json:"p99_us"`
	P999Us float64 `json:"p999_us"`
	MeanUs float64 `json:"mean_us"`
}

type benchResult struct {
	System           string         `json:"system"`
	InferenceBackend string         `json:"inference_backend"`
	NumCells         int            `json:"num_cells"`
	CpisPerCell      int            `json:"cpis_per_cell"`
	AlertsEmitted    int            `json:"alerts_emitted"`
	E2E              latencyStatsUs `json:"e2e"`
	StageCleave      latencyStatsUs `json:"stage_cleave"`
	StageWeft        latencyStatsUs `json:"stage_weft"`
	StageEmit        latencyStatsUs `json:"stage_emit"`
	Precision        float64        `json:"precision"`
	Recall           float64        `json:"recall"`
	F1               float64        `json:"f1"`
	NumGC            uint32         `json:"gc_cycles"`
	GcPauseTotalUs   float64        `json:"gc_pause_total_us"`
}

func computeStats(samples []int64) latencyStatsUs {
	if len(samples) == 0 {
		return latencyStatsUs{}
	}
	cp := make([]int64, len(samples))
	copy(cp, samples)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })

	pct := func(q float64) float64 {
		idx := int(math.Ceil(q*float64(len(cp)))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= len(cp) {
			idx = len(cp) - 1
		}
		return float64(cp[idx]) / 1000.0
	}
	var sum float64
	for _, v := range cp {
		sum += float64(v)
	}
	return latencyStatsUs{
		P50Us:  pct(0.50),
		P99Us:  pct(0.99),
		P999Us: pct(0.999),
		MeanUs: (sum / float64(len(cp))) / 1000.0,
	}
}

// Radix-2 Cooley-Tukey FFT on a power-of-2 complex64 slice.
func fftRadix2(x []complex64) {
	n := len(x)
	// Bit-reversal permutation
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	for length := 2; length <= n; length <<= 1 {
		ang := -2.0 * math.Pi / float64(length)
		wlen := complex(float32(math.Cos(ang)), float32(math.Sin(ang)))
		for i := 0; i < n; i += length {
			w := complex(float32(1), float32(0))
			half := length >> 1
			for j := 0; j < half; j++ {
				u := x[i+j]
				v := x[i+j+half] * w
				x[i+j] = u + v
				x[i+j+half] = u - v
				w *= wlen
			}
		}
	}
}

func loadTrace(path string) (traceHeader, [][][][]complex64, []groundTruth, error) {
	f, err := os.Open(path)
	if err != nil {
		return traceHeader{}, nil, nil, err
	}
	defer f.Close()

	var hdr traceHeader
	if err := binary.Read(f, binary.LittleEndian, &hdr); err != nil {
		return hdr, nil, nil, err
	}
	if string(hdr.Magic[:]) != "GLINTSDF" {
		return hdr, nil, nil, fmt.Errorf("invalid GLINTSDF magic")
	}

	echoes := make([][][][]complex64, hdr.NumCpis)
	labels := make([]groundTruth, hdr.NumCpis)
	rawFloats := make([]float32, hdr.NumRangeBins*2)

	for cpi := 0; cpi < int(hdr.NumCpis); cpi++ {
		if err := binary.Read(f, binary.LittleEndian, &labels[cpi]); err != nil {
			return hdr, nil, nil, err
		}
		echoes[cpi] = make([][][]complex64, hdr.NumCells)
		for cell := 0; cell < int(hdr.NumCells); cell++ {
			echoes[cpi][cell] = make([][]complex64, hdr.NumDopplerBins)
			for sym := 0; sym < int(hdr.NumDopplerBins); sym++ {
				if err := binary.Read(f, binary.LittleEndian, rawFloats); err != nil {
					return hdr, nil, nil, err
				}
				taps := make([]complex64, hdr.NumRangeBins)
				for r := 0; r < int(hdr.NumRangeBins); r++ {
					taps[r] = complex(rawFloats[2*r], rawFloats[2*r+1])
				}
				echoes[cpi][cell][sym] = taps
			}
		}
	}
	return hdr, echoes, labels, nil
}

func runGoBaseline(echoes [][][][]complex64, labels []groundTruth, numCells, commPerSensing int) benchResult {
	var memBefore, memAfter runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&memBefore)

	hann := make([]float32, numDopplerBins)
	for i := range hann {
		hann[i] = float32(0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(numDopplerBins-1))))
	}

	ch := make(chan radioFrame, 2048)
	var wg sync.WaitGroup
	var mu sync.Mutex
	var e2eNs, cleaveNs, weftNs, emitNs []int64
	alerts := 0

	wg.Add(1)
	go func() {
		defer wg.Done()
		cpiBufs := make([][][]complex64, numCells)
		for f := range ch {
			if f.Kind != 1 {
				continue
			}
			cid := int(f.CellID) % numCells
			cpiBufs[cid] = append(cpiBufs[cid], f.Taps)
			if len(cpiBufs[cid]) == numDopplerBins {
				// Idiomatic Go slice allocations per CPI (exercises GC)
				rdPower := make([][]float32, numDopplerBins)
				for d := 0; d < numDopplerBins; d++ {
					rdPower[d] = make([]float32, numRangeBins)
				}
				half := numDopplerBins / 2
				for r := 0; r < numRangeBins; r++ {
					var mean complex64
					for d := 0; d < numDopplerBins; d++ {
						mean += cpiBufs[cid][d][r]
					}
					mean /= complex(float32(numDopplerBins), 0)
					col := make([]complex64, numDopplerBins)
					for d := 0; d < numDopplerBins; d++ {
						col[d] = (cpiBufs[cid][d][r] - mean) * complex(hann[d], 0)
					}
					fftRadix2(col)
					for d := 0; d < numDopplerBins; d++ {
						mag := cmplx.Abs(complex128(col[d])) / float64(numDopplerBins)
						p := mag * mag
						if p < 1e-12 {
							p = 1e-12
						}
						rdPower[(d+half)%numDopplerBins][r] = float32(10.0 * math.Log10(p))
					}
				}
				cpiBufs[cid] = cpiBufs[cid][:0]
				tCleave := time.Now().UnixNano()

				// CA-CFAR peak detection
				var sumDb float64
				count := 0
				peakDb := float32(-1e9)
				for d := 0; d < numDopplerBins; d++ {
					if d == half {
						continue
					}
					for r := 1; r < numRangeBins; r++ {
						v := rdPower[d][r]
						sumDb += float64(v)
						count++
						if v > peakDb {
							peakDb = v
						}
					}
				}
				snr := peakDb - float32(sumDb/float64(count))
				tInfer := time.Now().UnixNano()
				if snr >= 12.0 {
					tEmit := time.Now().UnixNano()
					mu.Lock()
					alerts++
					e2eNs = append(e2eNs, max64(1, tEmit-f.IngressNs))
					cleaveNs = append(cleaveNs, max64(1, tCleave-f.IngressNs))
					weftNs = append(weftNs, max64(1, tInfer-tCleave))
					emitNs = append(emitNs, max64(1, tEmit-tInfer))
					mu.Unlock()
				}
			}
		}
	}()

	for cpi := 0; cpi < len(echoes); cpi++ {
		for sym := 0; sym < numDopplerBins; sym++ {
			for cell := 0; cell < numCells; cell++ {
				srcCell := cell % len(echoes[cpi])
				for k := 0; k < commPerSensing; k++ {
					payload := make([]byte, 64)
					ch <- radioFrame{
						Kind:      0,
						CellID:    uint16(cell),
						FrameSeq:  uint32(cpi*numDopplerBins + sym + k),
						IngressNs: time.Now().UnixNano(),
						Payload:   payload,
					}
				}
				tapsCopy := make([]complex64, numRangeBins)
				copy(tapsCopy, echoes[cpi][srcCell][sym])
				ch <- radioFrame{
					Kind:      1,
					CellID:    uint16(cell),
					FrameSeq:  uint32(cpi*numDopplerBins + sym),
					IngressNs: time.Now().UnixNano(),
					Taps:      tapsCopy,
				}
			}
			time.Sleep(30 * time.Microsecond)
		}
	}
	close(ch)
	wg.Wait()

	runtime.ReadMemStats(&memAfter)
	gcCycles := memAfter.NumGC - memBefore.NumGC
	gcPauseUs := float64(memAfter.PauseTotalNs-memBefore.PauseTotalNs) / 1000.0

	expected := 0
	for _, l := range labels {
		if l.TargetClass != 0 {
			expected++
		}
	}
	tp := minInt(alerts, expected)
	fp := maxInt(0, alerts-expected)
	fn := maxInt(0, expected-alerts)
	prec := float64(tp) / float64(maxInt(1, tp+fp))
	rec := float64(tp) / float64(maxInt(1, tp+fn))
	f1 := 0.0
	if prec+rec > 0 {
		f1 = 2.0 * prec * rec / (prec + rec)
	}

	return benchResult{
		System:           "GoSDF (goroutines+GC)",
		InferenceBackend: "go-cfar-cpu",
		NumCells:         numCells,
		CpisPerCell:      len(echoes),
		AlertsEmitted:    alerts,
		E2E:              computeStats(e2eNs),
		StageCleave:      computeStats(cleaveNs),
		StageWeft:        computeStats(weftNs),
		StageEmit:        computeStats(emitNs),
		Precision:        prec,
		Recall:           rec,
		F1:               f1,
		NumGC:            gcCycles,
		GcPauseTotalUs:   gcPauseUs,
	}
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

type stabilitySample struct {
	System         string  `json:"system"`
	ElapsedS       int     `json:"elapsed_s"`
	RssMb          float64 `json:"rss_mb"`
	AlertsInWindow int     `json:"alerts_in_window"`
	P50Us          float64 `json:"p50_us"`
	P99Us          float64 `json:"p99_us"`
	CumulativeGCs  uint32  `json:"gc_cycles"`
}

func currentRssMb() float64 {
	raw, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	parts := strings.Fields(string(raw))
	if len(parts) < 2 {
		return 0
	}
	pages, err := strconv.ParseUint(parts[1], 10, 64)
	if err != nil {
		return 0
	}
	return (float64(pages) * 4096.0) / (1024.0 * 1024.0)
}

func runGoStress(echoes [][][][]complex64, numCells, durationSecs, commPerSensing, paceUs int) []stabilitySample {
	var memBefore runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&memBefore)

	hann := make([]float32, numDopplerBins)
	for i := range hann {
		hann[i] = float32(0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(numDopplerBins-1))))
	}

	ch := make(chan radioFrame, 4096)
	var wg sync.WaitGroup
	var mu sync.Mutex
	var winE2e []int64

	wg.Add(1)
	go func() {
		defer wg.Done()
		cpiBufs := make([][][]complex64, numCells)
		for f := range ch {
			if f.Kind != 1 {
				continue
			}
			cid := int(f.CellID) % numCells
			cpiBufs[cid] = append(cpiBufs[cid], f.Taps)
			if len(cpiBufs[cid]) == numDopplerBins {
				rdPower := make([][]float32, numDopplerBins)
				for d := 0; d < numDopplerBins; d++ {
					rdPower[d] = make([]float32, numRangeBins)
				}
				half := numDopplerBins / 2
				for r := 0; r < numRangeBins; r++ {
					var mean complex64
					for d := 0; d < numDopplerBins; d++ {
						mean += cpiBufs[cid][d][r]
					}
					mean /= complex(float32(numDopplerBins), 0)
					col := make([]complex64, numDopplerBins)
					for d := 0; d < numDopplerBins; d++ {
						col[d] = (cpiBufs[cid][d][r] - mean) * complex(hann[d], 0)
					}
					fftRadix2(col)
					for d := 0; d < numDopplerBins; d++ {
						mag := cmplx.Abs(complex128(col[d])) / float64(numDopplerBins)
						p := mag * mag
						if p < 1e-12 {
							p = 1e-12
						}
						rdPower[(d+half)%numDopplerBins][r] = float32(10.0 * math.Log10(p))
					}
				}
				cpiBufs[cid] = cpiBufs[cid][:0]

				var sumDb float64
				count := 0
				peakDb := float32(-1e9)
				for d := 0; d < numDopplerBins; d++ {
					if d == half {
						continue
					}
					for r := 1; r < numRangeBins; r++ {
						v := rdPower[d][r]
						sumDb += float64(v)
						count++
						if v > peakDb {
							peakDb = v
						}
					}
				}
				if peakDb-float32(sumDb/float64(count)) >= 12.0 {
					lat := max64(1, time.Now().UnixNano()-f.IngressNs)
					mu.Lock()
					winE2e = append(winE2e, lat)
					mu.Unlock()
				}
			}
		}
	}()

	var samples []stabilitySample
	start := time.Now()
	nextSec := 1
	cpi := 0
	for int(time.Since(start).Seconds()) < durationSecs {
		srcCpi := cpi % len(echoes)
		for sym := 0; sym < numDopplerBins; sym++ {
			for cell := 0; cell < numCells; cell++ {
				srcCell := cell % len(echoes[srcCpi])
				for k := 0; k < commPerSensing; k++ {
					payload := make([]byte, 64)
					ch <- radioFrame{
						Kind:      0,
						CellID:    uint16(cell),
						FrameSeq:  uint32(cpi*numDopplerBins + sym + k),
						IngressNs: time.Now().UnixNano(),
						Payload:   payload,
					}
				}
				tapsCopy := make([]complex64, numRangeBins)
				copy(tapsCopy, echoes[srcCpi][srcCell][sym])
				ch <- radioFrame{
					Kind:      1,
					CellID:    uint16(cell),
					FrameSeq:  uint32(cpi*numDopplerBins + sym),
					IngressNs: time.Now().UnixNano(),
					Taps:      tapsCopy,
				}
			}
			if paceUs > 0 {
				time.Sleep(time.Duration(paceUs) * time.Microsecond)
			}
		}
		cpi++
		elapsed := int(time.Since(start).Seconds())
		if elapsed >= nextSec {
			mu.Lock()
			batch := make([]int64, len(winE2e))
			copy(batch, winE2e)
			winE2e = winE2e[:0]
			mu.Unlock()
			var ms runtime.MemStats
			runtime.ReadMemStats(&ms)
			st := computeStats(batch)
			samples = append(samples, stabilitySample{
				System:         "GoSDF (Goroutines+GC)",
				ElapsedS:       nextSec,
				RssMb:          currentRssMb(),
				AlertsInWindow: len(batch),
				P50Us:          st.P50Us,
				P99Us:          st.P99Us,
				CumulativeGCs:  ms.NumGC - memBefore.NumGC,
			})
			nextSec = elapsed + 1
		}
	}
	close(ch)
	wg.Wait()
	return samples
}

func main() {
	cellsFlag := flag.String("cells", "1,2,4", "Comma-separated cell counts")
	traceFlag := flag.String("trace", "sionna_rt_gen/traces/munich_sionna_4cell.bin", "Path to binary GLINTSDF trace")
	commFlag := flag.Int("comm-per-sensing", 4, "Comm frames per sensing echo")
	paceFlag := flag.Int("pace-us", 30, "Per-symbol pacing in microseconds")
	stressSecs := flag.Int("stress-secs", 0, "Sustained stability stress test seconds")
	stressCells := flag.Int("stress-cells", 4, "Cells for stress test")
	jsonOut := flag.String("json-out", "/tmp/go_baseline_results.json", "Output JSON report")
	stressJsonOut := flag.String("stress-json-out", "/tmp/go_stability.json", "Output stability JSON report")
	flag.Parse()

	_, echoes, labels, err := loadTrace(*traceFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load trace: %v\n", err)
		os.Exit(1)
	}

	if *stressSecs > 0 {
		samples := runGoStress(echoes, *stressCells, *stressSecs, *commFlag, *paceFlag)
		raw, _ := json.MarshalIndent(samples, "", "  ")
		if err := os.WriteFile(*stressJsonOut, raw, 0644); err != nil {
			fmt.Fprintf(os.Stderr, "failed to write stress JSON: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("Saved Go stability stress series (%ds) to %s\n", len(samples), *stressJsonOut)
		return
	}

	fmt.Printf("%-26s %5s %6s %9s %9s %9s %8s %6s %6s\n",
		"System", "Cells", "Alerts", "E2E P50", "E2E P99", "E2E P99.9", "Cleave50", "F1", "GCs")
	fmt.Println(strings.Repeat("-", 96))

	var results []benchResult
	for _, s := range strings.Split(*cellsFlag, ",") {
		c, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || c <= 0 {
			continue
		}
		r := runGoBaseline(echoes, labels, c, *commFlag)
		results = append(results, r)
		fmt.Printf("%-26s %5d %6d %7.1fus %7.1fus %7.1fus %6.1fus %6.3f %6d\n",
			r.System, r.NumCells, r.AlertsEmitted, r.E2E.P50Us, r.E2E.P99Us, r.E2E.P999Us,
			r.StageCleave.P50Us, r.F1, r.NumGC)
	}

	raw, _ := json.MarshalIndent(results, "", "  ")
	if err := os.WriteFile(*jsonOut, raw, 0644); err != nil {
		fmt.Fprintf(os.Stderr, "failed to write JSON: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("\nSaved Go baseline JSON to %s\n", *jsonOut)
}
