//! Low-latency alert emission sinks for WeftSDF (`ChannelAlertSink` and `UdpAlertSink`).

use crossbeam_channel::Sender;
use glint_proto::{now_ns, SpatialAlert};
use std::net::{SocketAddr, UdpSocket};

/// Sink interface receiving fully stamped [`SpatialAlert`]s from WeftSDF.
pub trait AlertSink: Send {
    fn emit(&mut self, alert: SpatialAlert);
}

/// Lock-free in-process channel sink (used by `glint-bench` and embedded consumers).
pub struct ChannelAlertSink {
    tx: Sender<SpatialAlert>,
}

impl ChannelAlertSink {
    pub fn new(tx: Sender<SpatialAlert>) -> Self {
        Self { tx }
    }
}

impl AlertSink for ChannelAlertSink {
    #[inline]
    fn emit(&mut self, mut alert: SpatialAlert) {
        alert.timestamps.t_alert_emit_ns = now_ns();
        let _ = self.tx.try_send(alert);
    }
}

/// Zero-copy binary UDP datagram sink emitting raw `#[repr(C)] SpatialAlert` frames.
pub struct UdpAlertSink {
    socket: UdpSocket,
    target: SocketAddr,
}

impl UdpAlertSink {
    pub fn bind(bind_addr: &str, target: SocketAddr) -> std::io::Result<Self> {
        let socket = UdpSocket::bind(bind_addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self { socket, target })
    }
}

impl AlertSink for UdpAlertSink {
    #[inline]
    fn emit(&mut self, mut alert: SpatialAlert) {
        alert.timestamps.t_alert_emit_ns = now_ns();
        let _ = self.socket.send_to(alert.as_bytes(), self.target);
    }
}
