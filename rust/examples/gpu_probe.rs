// Vulkan adapter probe — confirms wgpu sees the GPU on this glibc-2.31 box (where Node/Dawn can't).
// Run: cargo run --example gpu_probe --features gpu
fn main() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        println!("Vulkan adapters found: {}", adapters.len());
        for a in &adapters {
            let i = a.get_info();
            println!("  - {} | type={:?} | driver={} {}", i.name, i.device_type, i.driver, i.driver_info);
        }
        let chosen = instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }).await;
        match chosen {
            Some(a) => { let i = a.get_info(); println!("CHOSEN: {} ({:?})", i.name, i.backend); }
            None => println!("CHOSEN: none"),
        }
    });
}
