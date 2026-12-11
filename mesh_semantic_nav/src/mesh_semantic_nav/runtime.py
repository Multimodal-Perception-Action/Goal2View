"""Single-GPU Isaac startup; no BIOS/driver/server configuration changes."""
def launch_app(device='cuda:0',cameras=True):
    import os
    if not device.startswith('cuda:'): raise ValueError('Select one physical CUDA GPU explicitly')
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('Do not remap CUDA while Vulkan uses physical GPU ordinals; use --device cuda:N')
    from isaaclab.app import AppLauncher
    flags='--/validate/p2p/enabled=false --/validate/p2p/memoryCheck/enabled=false --/validate/iommu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8'
    if not cameras: flags+=' --/app/renderer/enabled=false --/ngx/enabled=false'
    launcher=AppLauncher(headless=True,enable_cameras=cameras,device=device,multi_gpu=False,
        kit_args=flags)
    launcher.effective_device=device
    return launcher
