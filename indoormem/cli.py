#!/usr/bin/env python3
"""IndoorMem: four inputs -> controls/relevance -> persistent fast inference."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
from indoormem.paths import PROJECT_ROOT as ROOT
from indoormem.config import DEFAULT_CONFIG, config, check_weights

def backend_arguments(args, cfg, prepared, captions):
    out = ['--source-root',str(prepared),'--captions',str(captions),'--output-dir',str(args.output_dir/'results'),
           '--cache-dir',str(args.output_dir/'cache'), 'infer' if args.stage == 'infer' else ('precompute' if args.stage == 'precompute' else 'all'),
           '--attention-mode','relevance','--static-cache','--async-save']
    for k,v in cfg.items():
        flag = '--'+k.replace('_','-')
        out += [flag if v else '--no-'+k.replace('_','-')] if isinstance(v,bool) else [flag,str(v)]
    if args.resume: out.append('--resume')
    if args.verify_static_cache: out.append('--verify-static-cache')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',nargs='?',choices=('validate','prepare','precompute','infer','all'),default='all')
    p.add_argument('--data-root',type=Path,default=Path(os.environ.get('INDOORMEM_DATA_ROOT', str(ROOT / 'data'))))
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs')
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--case',dest='cases',nargs='+',help='Select case_N folders (default: all, numeric order)')
    p.add_argument('--num-gpus',type=int)
    p.add_argument('--workers',type=int)
    p.add_argument('--device',help='Relevance precompute device; torchrun sets its own LOCAL_RANK')
    p.add_argument('--num-inference-steps',type=int,help='Override 50 only for an explicitly shortened smoke run')
    p.add_argument('--door-relevance-mode',choices=('strict','motion'),
                   help='Override configured door relevance for every selected case (default: strict)')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true',help='Read four inputs and local weight inventory; no writes/model loading')
    p.add_argument('--verify-static-cache',action='store_true',help='Slow diagnostic: recompute cache hits and require exact equality')
    args=p.parse_args(argv)
    args.data_root=args.data_root.expanduser().resolve(); args.output_dir=args.output_dir.expanduser().resolve()
    if args.output_dir == args.data_root or args.data_root in args.output_dir.parents:
        raise ValueError('Output directory must be outside the input dataset')
    cfg=config(args.config.expanduser().resolve(),args)
    if args.door_relevance_mode is not None:
        cfg['door_relevance_mode']=args.door_relevance_mode
    from indoormem.prepare import discover, load_case, prepare_case, check_prepared, write
    paths=discover(args.data_root,args.cases)
    cases=[load_case(path) for path in paths]
    check_weights(cfg)
    print(f'Validated {len(cases)} cases / {sum(len(c["windows"]) for c in cases)} clips; persistent model, static cache, async export.',flush=True)
    for c in cases:
        print(f'  {c["path"].name}: {c["camera"]["frame_count"]} source frames -> {c["windows"][-1][1]} output frames, {len(c["windows"])} clips',flush=True)
    prepared=args.output_dir/'prepared'; captions=args.output_dir/'captions.json'
    if args.stage == 'validate' or args.dry_run:
        print('Validation complete. No model loaded; no outputs written.',flush=True)
        return 0
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'.run.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError(f'Another job is using {args.output_dir}')
        for case in cases:
            if args.stage == 'infer':
                if not check_prepared(prepared/case['path'].name,case['signature']):
                    raise ValueError(f'Missing derived inputs: run all/precompute first ({case["path"].name})')
            else: prepare_case(case,prepared,cfg['workers'])
        if args.stage == 'prepare': return 0
        write(captions,{k:v for c in cases for k,v in c['captions'].items()})
        write(args.output_dir/'settings.json',dict(config=cfg, persistent_model=True,static_cache=True,async_save=True,cases=[c['path'].name for c in cases],inputs={c['path'].name:c['signature']['inputs'] for c in cases}))
        from indoormem.runtime import batch as fast
        return fast.run(fast.parse_args(backend_arguments(args,cfg,prepared,captions)))


def entrypoint():
    try: raise SystemExit(main())
    except KeyboardInterrupt: raise SystemExit(130)
    except (ValueError,OSError,KeyError) as error: raise SystemExit(f'Error: {error}') from error


if __name__ == "__main__":
    entrypoint()
