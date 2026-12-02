"""Measure trained ablations without constructing a solver, loss or optimizer."""
import argparse
import copy
import importlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPERIMENTS = {
    'baseline': ('D_FINE_N_Baseline', None),
    'n5': ('D_FINE_N_UIE_Ours_N_5', None),
    'ours6': ('D_FINE_N_UIE_Ours_6', 'JointUIEDetector'),
    'no_join': ('D_FINE_N_UIE_Ours_6_no_join', 'IndependentUIEDetector'),
    'baseline_join': ('D_FINE_N_UIE_Ours_Baseline_join', 'JointUIEDetector'),
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=EXPERIMENTS, required=True)
    p.add_argument('--dataset', choices=['duo', 'utdac2020'], default='duo')
    p.add_argument('--data-root', help='Actual dataset root; remaps validation images, annotations and SAM regions')
    p.add_argument('-c', '--config', help='Use the exact training configuration')
    p.add_argument('-r', '--checkpoint', help='Default: config output_dir/best_stg2.pth')
    p.add_argument('--weights', choices=['auto', 'model', 'ema'], default='auto')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--precision', choices=['fp32', 'amp'], default='fp32')
    p.add_argument('--graph', choices=['deploy', 'eval'], default='deploy')
    p.add_argument('--postprocess', action='store_true', help='Also time original DFINEPostProcessor')
    p.add_argument('--flops', action='store_true', help='Also estimate FLOPs with calflops and the project custom-op reserve')
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--iterations', type=int, default=300)
    p.add_argument('--samples', type=int, default=16, help='Preload this many real validation images')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output', help='New JSON report; refuses to overwrite an existing file')
    return p


def main():
    args = parser().parse_args()
    if min(args.iterations, args.samples, args.threads) < 1 or args.warmup < 1:
        raise ValueError('iterations, samples, threads and warmup must be positive')
    if args.output and Path(args.output).exists():
        raise FileExistsError(args.output)
    import torch
    from PIL import Image
    import numpy as np
    from torch.nn import functional as F
    from src.core import YAMLConfig

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('This benchmark requires CUDA; do not compare CPU and GPU numbers')
    torch.cuda.set_device(device)
    # Explicitly consistent FP32 settings across separately launched experiments.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    package, wrapper = EXPERIMENTS[args.experiment]
    if args.experiment == 'n5':
        importlib.import_module(package + '.model')
    elif wrapper:
        importlib.import_module(package)
    if args.config:
        config = Path(args.config)
    elif args.experiment == 'baseline':
        config = ROOT / package / f'dfine_hgnetv2_n_{args.dataset}_baseline.yml'
    elif args.experiment == 'n5':
        config = ROOT / package / ('config_duo.yml' if args.dataset == 'duo' else 'config_utdac2020.yml')
    else:
        config = ROOT / package / f'dfine_hgnetv2_n_{args.dataset}.yml'
    cfg = YAMLConfig(str(config))  # One experiment/config per process avoids registry conflicts.
    cfg.yaml_cfg.setdefault('HGNetv2', {})['pretrained'] = False
    checkpoint_path = Path(args.checkpoint or str(Path(cfg.output_dir) / 'best_stg2.pth'))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    use_ema = args.weights == 'ema' or (args.weights == 'auto' and checkpoint.get('ema') is not None)
    if use_ema:
        state = checkpoint['ema']['module']
        weight_source = 'ema.module'
    else:
        state = checkpoint['model']
        weight_source = 'model'
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    detector = cfg.model
    if wrapper:
        components = importlib.import_module(package + '.components')
        sam_module = importlib.import_module(package + '.sam_region_enhance_net')
        sam_config = checkpoint.get('sam_uie_config')
        if not sam_config or sam_config.get('type') != 'SAMRegionEnhanceNet':
            raise ValueError('A complete trained joint/independent checkpoint with sam_uie_config is required')
        enhancer = sam_module.SAMRegionEnhanceNet(width=sam_config['width'])
        model = getattr(components, wrapper)(enhancer, detector, preview_count=0)
        load_labels = importlib.import_module(package + '.region_data').load_region_labels
    else:
        model = detector
    # Never silently skip missing/mismatched trained tensors as a COCO-tuning loader would.
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    model.eval()
    # Count all model parameters, including frozen ones; exclude buffers and losses.
    params_before_deploy = sum(parameter.numel() for parameter in model.parameters())
    if args.graph == 'deploy':
        detector.deploy()
    params = sum(parameter.numel() for parameter in model.parameters())
    detector_params = sum(parameter.numel() for parameter in detector.parameters())
    enhancer_params = sum(parameter.numel() for parameter in model.enhancer.parameters()) if wrapper else 0
    model.to(device)
    postprocessor = cfg.postprocessor.to(device).eval() if args.postprocess else None
    height, width = cfg.yaml_cfg.get('eval_spatial_size', [640, 640])
    data = dict(cfg.yaml_cfg['val_dataloader']['dataset'])
    if args.data_root:
        dataset_root = Path(args.data_root)
        # Preserve the configured split and annotation filename, replacing only the root.
        data['img_folder'] = str(dataset_root / 'images' / Path(data['img_folder']).name)
        data['ann_file'] = str(dataset_root / 'annotations' / Path(data['ann_file']).name)
        if data.get('region_dir'):
            data['region_dir'] = str(dataset_root / 'images' / Path(data['region_dir']).name)
    for key in ('img_folder', 'ann_file'):
        if not Path(data[key]).exists():
            raise FileNotFoundError(f"Missing {key}: {data[key]}")
    if wrapper and data.get('region_dir') and not Path(data['region_dir']).is_dir():
        raise FileNotFoundError(f"Missing SAM region_dir: {data['region_dir']}")
    annotations = json.loads(Path(data['ann_file']).read_text())
    records = sorted(annotations['images'], key=lambda item: item['id'])[:args.samples]
    if not records:
        raise ValueError('No validation images')
    inputs, sources, region_slots = [], [], []
    # All I/O, resizing, mask loading and host->GPU transfers happen before timing.
    for item in records:
        path = Path(data['img_folder']) / item['file_name']
        with Image.open(path) as image:
            array = np.array(image.convert('RGB').resize((width, height), Image.Resampling.BILINEAR), copy=True)
        image = torch.from_numpy(array).permute(2, 0, 1).float()[None].div(255).to(device)
        labels = None
        if wrapper:
            labels = load_labels(path, data.get('region_dir'))
            labels = F.interpolate(labels[None, None].float(), size=(height, width), mode='nearest')[0].long()
            ids, inverse = labels.unique(sorted=True, return_inverse=True)
            labels = (inverse.reshape(labels.shape) + int(ids[0] != 0)).to(device)
            region_slots.append(int(labels.max().item()) + 1)
        sizes = torch.tensor([[item['height'], item['width']]], device=device)
        inputs.append((image, labels, sizes))
        sources.append(str(path))

    def forward(sample):
        image, labels, sizes = sample
        with torch.autocast(device_type='cuda', enabled=args.precision == 'amp'):
            # Actual experiment wrapper retains FP32 SAM scatter computation under AMP.
            prediction = model(image, sam_labels=labels) if wrapper else model(image)
            if postprocessor is not None:
                prediction = postprocessor(prediction, sizes)
            return prediction

    elapsed = []
    with torch.inference_mode():
        # Warm every preloaded sample, then run the requested minimum warmup iterations.
        for index in range(max(args.warmup, len(inputs))):
            forward(inputs[index % len(inputs)])
        torch.cuda.synchronize(device)
        for index in range(args.iterations):
            sample = inputs[index % len(inputs)]
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            prediction = forward(sample)
            torch.cuda.synchronize(device)
            elapsed.append((time.perf_counter() - start) * 1000)
            del prediction
    latency = statistics.mean(elapsed)
    report = dict(experiment=args.experiment, config=str(config.resolve()),
        validation_data=data,
        checkpoint=str(checkpoint_path.resolve()), weight_source=weight_source,
        architecture=package, graph=args.graph, precision=args.precision,
        params=params, params_M=params / 1e6, params_before_deploy=params_before_deploy,
        detector_params=detector_params, enhancer_params=enhancer_params,
        SAM_precision='fp32' if wrapper else None, batch_size=1,
        input_shape=[1, 3, height, width], gpu=torch.cuda.get_device_name(device),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(), threads=args.threads,
        tf32=False, cudnn_benchmark=True, warmup=max(args.warmup, len(inputs)),
        iterations=args.iterations, latency_ms=latency, fps=1000 / latency,
        median_ms=statistics.median(elapsed), p95_ms=float(np.percentile(elapsed, 95)),
        std_ms=statistics.pstdev(elapsed), samples=sources, SAM_region_slots=region_slots,
        includes_enhancer=bool(wrapper), includes_postprocess=args.postprocess,
        excludes=['disk_IO', 'resize', 'host_to_device', 'offline_SAM_segmentation', 'loss', 'backward'],
        timing='CUDA-synchronized host wall time, per batch=1 forward',
        per_iteration_ms=elapsed)
    print(f"{args.experiment}: Params={params / 1e6:.6f} M ({params:,}) | Latency={latency:.3f} ms/image | FPS={1000 / latency:.2f}")
    if wrapper:
        print(f"Params breakdown: enhancer={enhancer_params / 1e6:.6f} M + detector={detector_params / 1e6:.6f} M")
    print(f"Weights={weight_source}; {args.graph}; {args.precision}; enhancer={bool(wrapper)}; postprocess={args.postprocess}")
    if args.flops:
        # Profile only after timing, on a CPU copy: profiler hooks cannot affect latency.
        flops = estimate_flops(model, inputs[0], bool(wrapper))
        report['flops'] = flops
        print(f"FLOPs={flops['total'] / 1e9:.6f} G (1 MAC = 2 FLOPs; custom-op reserve included)")
        print('| Params (M) | FLOPs (G) | Latency (ms/image) | FPS |')
        print('| --- | --- | --- | --- |')
        print(f"| {params / 1e6:.6f} | {flops['total'] / 1e9:.6f} | {latency:.3f} | {1000 / latency:.2f} |")
        print('FLOPs scope: model forward only; excludes postprocess and offline SAM segmentation.')
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(f'Report: {destination}')


def estimate_flops(model, sample, has_enhancer):
    import torch
    try:
        from calflops import calculate_flops
    except ImportError as exc:
        raise RuntimeError('FLOPs requires calflops from the project requirements; install it in the training environment.') from exc
    measured = copy.deepcopy(model).cpu().float().eval()
    class ForwardOnly(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, image, labels=None):
            return self.network(image, sam_labels=labels) if has_enhancer else self.network(image)

    # Match the explicit custom-operation reserve in existing N_5/Ours_6 profilers.
    # These are conservative estimates, not exact hardware operation counters.
    extra = [0]
    handles = []
    def reserve(module, inputs, output):
        name = type(module).__name__
        if name == 'MSDeformableAttention':
            extra[0] += output.numel() * sum(module.num_points_list) * 12
        elif name == 'DenseBottleneck':
            extra[0] += output.numel() * 8
        elif name == 'DySample':
            extra[0] += output.numel() * 12
        elif name in ('CAF', 'CAF_Down'):
            extra[0] += sum(value.numel() for value in inputs[0]) * 8
        elif name == 'SpatialScaleSelection':
            extra[0] += output.numel() * 24
        elif name == 'GatedBlock':
            extra[0] += output.numel() * 6
        elif name == 'SAMRegionEnhanceNet':
            image, labels = inputs
            extra[0] += (image.shape[0] * image.shape[-2] * image.shape[-1] * (8 * module.width + 40)
                         + image.shape[0] * (int(labels.max()) + 1) * (4 * module.width + 32))
    names = {'MSDeformableAttention', 'DenseBottleneck', 'DySample', 'CAF', 'CAF_Down',
             'SpatialScaleSelection', 'GatedBlock', 'SAMRegionEnhanceNet'}
    for module in measured.modules():
        if type(module).__name__ in names:
            handles.append(module.register_forward_hook(reserve))
    image, labels, _ = sample
    args = [image.cpu().float(), labels.cpu()] if has_enhancer else [image.cpu().float()]
    try:
        with torch.no_grad():
            raw, macs, _ = calculate_flops(model=ForwardOnly(measured), args=args,
                print_results=False, print_detailed=False, output_as_string=False)
    finally:
        for handle in handles:
            handle.remove()
    return dict(total=int(raw) + extra[0], calflops=int(raw), macs=int(macs),
                custom_op_reserve=extra[0], sample_scope='first preloaded validation image')


if __name__ == '__main__':
    main()
