import sys, time, json, platform, statistics as st
sys.path.insert(0, r'D:/Code Stuffs/FPT2026_KLTN/FisheyeDistortion/scripts/_tools'); sys.path.insert(0, r'D:/Code Stuffs/FPT2026_KLTN/FisheyeDistortion/scripts')
import numpy as np, torch, eval_v3_local as ev, model_polar as mp
ev.import_heavy()
print('threads', torch.get_num_threads(), platform.processor())
S = [('polar','fisheye-polar-w1-v3d',(1,1,512,256),'Polar'),('tinyvit','fisheye-tinyvit-21m-v3-d',(1,3,224,224),'TinyViT-21M'),
     ('dino','fisheye-dinov2-s14-v3-d',(1,3,224,224),'DINOv2'),('tinyvit','fisheye-tinyvit-5m-v3-d',(1,3,224,224),'TinyViT-5M'),
     ('tinycnn','fisheye-tinycnn-224-v3-d',(1,3,224,224),'TinyCNN-224')]
out = {}
for kind, d, shp, name in S:
    m = ev.load_model(kind, d).eval(); x = torch.randn(*shp)
    with torch.inference_mode():
        for _ in range(15): m(x)
        rounds = []
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(30): m(x)
            rounds.append((time.perf_counter()-t)/30*1000)
    out[name] = dict(ms_median=round(st.median(rounds),2), ms_min=round(min(rounds),2), ms_max=round(max(rounds),2),
                     params_M=round(sum(p.numel() for p in m.parameters())/1e6,3))
    print(name, out[name], flush=True)
f = np.random.randint(0,255,(640,640,3),np.uint8); t=time.perf_counter()
for _ in range(200): mp.to_polar(f)
out['polar_unwrap_ms'] = round((time.perf_counter()-t)/200*1000,2); print(out['polar_unwrap_ms'])
json.dump(out, open(sys.argv[1],'w'), indent=1)
