use wgpu_conduit::GpuContext;

#[tokio::main]
async fn main() {
    let mut context = GpuContext::builder().init().await
        .expect("failed to initialize gpu context");

    
}