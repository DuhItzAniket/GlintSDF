fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=../glint-proto/proto/glint_sdf.proto");
    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(
            &["../glint-proto/proto/glint_sdf.proto"],
            &["../glint-proto/proto"],
        )?;
    Ok(())
}
