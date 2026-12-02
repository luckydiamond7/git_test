"""Verify V2 exactness against original code, including actual SAM outputs."""
import ast,hashlib,inspect,json,sys,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
import precompute_region_masks as old
import precompute_region_masks_v2 as new
ROOT=Path(__file__).resolve().parent

def check_equal_outputs(source,relative,rgb,regions,tmp):
    before=time.perf_counter();old.save_bundle(source,relative,rgb,regions,tmp/'old');old_time=time.perf_counter()-before
    before=time.perf_counter();new.save_bundle(source,relative,rgb,regions,tmp/'new');new_time=time.perf_counter()-before
    hashes={}
    for original,replacement in zip(old.output_paths(tmp/'old',relative),new.output_paths(tmp/'new',relative)):
        assert original.read_bytes()==replacement.read_bytes(),original
        hashes[str(original.relative_to(tmp/'old'))]=hashlib.sha256(original.read_bytes()).hexdigest()
    return dict(original_save_seconds=old_time,v2_save_seconds=new_time,three_files_byte_identical=True,hashes=hashes)


def main():
    assert ast.dump(ast.parse(inspect.getsource(old.build_generator)))==ast.dump(ast.parse(inspect.getsource(new.build_generator)))
    rng=np.random.default_rng(2030);rle_count=0;selection_count=0
    for h,w in [(0,0),(1,1),(1,23),(31,1),(15,19),(87,91)]:
        for density in [0.,.01,.25,.5,.99,1.]:
            for _ in range(4):
                mask=rng.random((h,w))<density
                for value in [mask,mask.T]:
                    assert old.encode_rle(value)==new.encode_rle(value);rle_count+=1
    for trial in range(18):
        h,w=47,61;regions=[]
        for index in range(18):
            mask=np.zeros((h,w),bool)
            y0,y1=sorted(rng.integers(0,h+1,size=2));x0,x1=sorted(rng.integers(0,w+1,size=2));mask[y0:y1,x0:x1]=True
            if index%7==0 and regions:mask=regions[-1]['segmentation'].copy()
            regions.append(dict(segmentation=mask,area=int(mask.sum()),predicted_iou=float(rng.uniform(.8,1)),stability_score=float(rng.uniform(.8,1)),test_id=index))
        for threshold in [0.,.25,.5,.92,1.]:
            for limit in [0,1,8]:
                a=old.select_regions(regions,(h,w),limit,0.,1.,threshold);b=new.select_regions(regions,(h,w),limit,0.,1.,threshold)
                assert [r['test_id'] for r in a]==[r['test_id'] for r in b]
                da=old.make_disjoint_regions(a,(h,w),1);db=new.make_disjoint_regions(b,(h,w),1)
                assert len(da)==len(db)
                assert all(np.array_equal(x[0],y[0]) and x[1]['test_id']==y[1]['test_id'] for x,y in zip(da,db))
                selection_count+=1
    for _ in range(20):
        rgb=rng.integers(0,256,(99,127,3),dtype=np.uint8);labels=rng.integers(0,33,(99,127),dtype=np.uint16)
        assert np.array_equal(old.visualize(rgb,labels),new.visualize(rgb,labels))
    report=dict(RLE_cases=rle_count,region_selection_cases=selection_count,visualization_cases=20,
                SAM_generator_source_unchanged=True,real_SAM_samples=[])
    with tempfile.TemporaryDirectory(prefix='sam_v2_exact_',dir='/root/autodl-tmp') as folder:
        tmp=Path(folder);sys.argv=['v2','--input-dir','/root/sqwu/D-FINE/data/DUO/images/train','--output-dir',str(tmp/'new')]
        args=new.parse_args();old_args=old.parse_args()
        assert vars(old_args)=={k:v for k,v in vars(args).items() if k!='timing_every'}
        generator=old.build_generator(old_args)
        for name in ['218.jpg','2182.jpg']:
            source=Path(args.input_dir)/name
            if not source.exists():
                record=json.loads((Path('/root/autodl-tmp/DUO/images/train-regions/regions')/(Path(name).stem+'.json')).read_text());source=Path(record['source'])
            rgb=np.array(Image.open(source).convert('RGB'));shape=rgb.shape[:2]
            print('GENERATE_REAL_SAM',source,shape,flush=True);raw=generator.generate(rgb)
            start=time.perf_counter();selected_old=old.select_regions(raw,shape,args.max_regions,args.min_area_ratio,args.max_area_ratio,args.duplicate_iou);old_post=time.perf_counter()-start
            start=time.perf_counter();selected_new=new.select_regions(raw,shape,args.max_regions,args.min_area_ratio,args.max_area_ratio,args.duplicate_iou);new_post=time.perf_counter()-start
            assert [id(r) for r in selected_old]==[id(r) for r in selected_new]
            a=old.make_disjoint_regions(selected_old,shape,args.min_region_pixels);b=new.make_disjoint_regions(selected_new,shape,args.min_region_pixels)
            assert len(a)==len(b) and all(np.array_equal(x[0],y[0]) for x,y in zip(a,b))
            if not a:a=[(np.ones(shape,dtype=bool),{'predicted_iou':0.,'stability_score':0.})];b=a
            result=check_equal_outputs(source,Path(source.name),rgb,b,tmp)
            result.update(image=source.name,shape=list(shape),regions=len(b),original_selection_seconds=old_post,v2_selection_seconds=new_post)
            report['real_SAM_samples'].append(result);print(json.dumps(result),flush=True)
        import shutil
        # Repair the last sample without invoking SAM and recover the exact JSON/PNG.
        relative=Path(source.name);mask_path,json_path,visual_path=new.output_paths(tmp/'new',relative)
        visual_path.unlink();payload=json.loads(json_path.read_text());payload['visualization']=None;json_path.write_text(json.dumps(payload))
        repair_input=tmp/'repair_input';repair_input.mkdir();shutil.copyfile(source,repair_input/source.name)
        args.input_dir=str(repair_input);args.output_dir=str(tmp/'new');args.skip_existing=True
        build=new.build_generator
        def forbidden(_):raise AssertionError('Repair must not rerun SAM')
        new.build_generator=forbidden
        try:new.run(args)
        finally:new.build_generator=build
        for original,replacement in zip(old.output_paths(tmp/'old',relative),new.output_paths(tmp/'new',relative)):
            assert original.read_bytes()==replacement.read_bytes()
        assert not list(tmp.rglob('*.tmp'))
        report['repair_recovers_original_files_without_SAM']=True
    report['checks_passed']=True
    (ROOT/'precompute_region_masks_v2_verification.json').write_text(json.dumps(report,indent=2))
    print('ALL_V2_EXACTNESS_CHECKS_PASSED',flush=True)

if __name__=='__main__':main()
