VERDICT: FAIL

# AUDIT-V257R · Wave 7 · a0f567e..17827a1 · team/AUDIT-V257R
Chặn merge với 2 P0 và 1 P1. Diff 3 tệp (+634/−66). Chỉ kiểm R-1, R-2, R-4, R-5 của `ivn/reg_auto.py` bằng preset gốc.
`ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V257R/ivn/__init__.py` trong venv (NumPy 2.5.5) và PythonSlicer (1.26.4).

## Kết quả các phản ví dụ cũ
- R-1 · 2.400 pháp tuyến xa bằng 0, có và bỏ `tooth_id` đều giữ 3.360 điểm, 960 hướng hợp lệ, phủ 0,285714, `UNKNOWN`, transform None. Trộn NaN vào các hàng 0 gây `AutoRegError` cả hai lượt.
- R-1 · 4×240 và 10×48 (seed 257/258, bán trục 2,4 / 1,8 / 2 mm), phủ điểm 0,666667. Bốn răng đầu có spatial/effective 0,309091/0,209703, rải (0,4,9,13) có 0,347368/0,666667. Đều `UNKNOWN` kể cả khi xóa hướng 10 răng xa. Giá trị effective phụ thuộc cách lấy 48 điểm.
- R-2 · `_aff` và `teeth_surface_from_mask` trả `AutoRegError` 36/36 lượt cho list, tuple, ndarray object × bool/np.bool_ × [0,3], [1,1] hoặc cả hai.
- R-4 · Chạy nguyên dòng 52–77 của `AUDIT_V257.md`. Với σZ = σX, C3/C4/C6 × I/R đều phủ 1 ở nghiệm thứ hai, chặn đúng 6/6 vì đối xứng. FDI 14–17 qua Rx(π) giữ 480→480 trên 600 điểm và 960→960 khi đối xứng gương.
- R-5 · X seed 257 và U·diag(10,10+1e−13,3) đều trùng 500/500/500 theo thứ tự R với t = (600, −500, 624.5) mm / ×7 / hoán vị seed 258 ánh xạ ngược. Khởi tạo lại RNG 257 mỗi lượt.

## Phản ví dụ mới
- **P0 R-1** · Dòng 813–823, 849–859, 1322–1333. 14 ellipsoid giống nhau, 4/14 diện tích = 0,285714, khe XY nhỏ nhất giữa hai nhóm ≥1,477 mm > bán kính khớp 1 mm. Chỉ giảm 240→48 điểm/răng ở 10 răng ngoài IOS làm `UNKNOWN` → `ESTIMATED` kể cả khi đặt các hướng xa bằng 0.
- Phủ điểm / spatial / effective đổi từ 0,285714 / 0,282432 / 0,285714 thành 0,666667 / 0,510612 / 0,666667. Phép tính bỏ qua các ô 2 mm không còn điểm. Bốn răng trải rộng giữ extent_ratio = 1. Cần kiểm diện tích phủ hoặc xác nhận mật độ mẫu đủ để ước lượng diện tích.
- **P0 R-2** · Dòng 102–122, 220. `_contains_bool` bỏ sót UserList, deque và list chứa hàng deque. bool và np.bool_ đều lọt cả hai hàm. Tâm dịch +1 mm theo X. Kiểm từng phần tử sequence trước ép số hoặc từ chối kiểu chưa hỗ trợ.
- **P1 R-4** · Dòng 915, 1197–1268. Chia 48 mặt phía +X thành ba tam giác tại trọng tâm, giữ nguyên bề mặt C3. Cả I/R đều trả `ESTIMATED`, reasons rỗng. Quay 120° quanh trục thật cho phủ 0,934483 và tỷ lệ năng lượng 0,925711 > 0,90.
- Tâm trung bình đỉnh lệch trục 0,631252 mm. Quay đúng hướng qua tâm này chỉ đạt 0,721033. Nên thử thêm trục qua trọng tâm diện tích trước khi kết luận duy nhất.
- **P2 R-5** · Dòng 385–396, 473–518. Với 50 vòng tròn, z=0..49, j=0..39 theo từng vòng, `a=j*2*pi/40+0.31*z`, `P=(5*cos(a),5*sin(a),0.5*z)`, chỉ trùng 271/270/273 theo thứ tự trên. Nhiều đỉnh đồng bán kính khiến argmax chọn trục không duy nhất.

## Tái hiện P0/P1 và P2 từ gốc worktree, dùng lại đúng dữ liệu tổng hợp và hàm run của vòng trước
```python
from pathlib import Path
from collections import UserList, deque
s = Path("docs/audit/AUDIT_V257.md").read_text(encoding="utf-8").splitlines()
def lines(a,b): return "\n".join(s[a-1:b])
exec(lines(22,42).replace("[2.4,1.8,2]", "[3.3,3.3,13]"))
p[:,:2] *= 1.15
exec(lines(43,45))
cfg = ra.AutoRegConfig(**pr.auto["config"])
J = [0,4,9,13]
tc = reg.ToothCenters((17,13,23,27),p[J])
ids = np.arange(3360).reshape(14,240)
ix = ids[J].ravel()
for size,zero in [(240,False),(48,False),(48,True)]:
    t = np.r_[ix,np.delete(ids,J,axis=0)[:,:size].ravel()]
    nn = n[t].copy()
    if zero: nn[960:] = 0
    o = run(d[ix],F[:4*len(f)],d[t],nn,teeth_ios=tc,teeth_cbct=tc,tooth_jaw="upper")
    print(o.status, *(o.metrics[k] for k in ("target_coverage","spatial_target_coverage","effective_target_coverage")))
A = np.eye(4).tolist()
A[0][3] = A[1][1] = True
mask = np.zeros((5,11,11),bool)
mask[2,2:-2,2:-2] = True
def center(a): return ra.teeth_surface_from_mask(mask,a,**pr.auto["surface"])[0].mean(0)
for B in (UserList(A),deque(A),list(map(deque,A))):
    print(ra._aff(B)[0,3],center(B)-center(np.eye(4)))
exec(lines(51,66).replace("(3,4,6)","(3,)"))
sel = np.argsort(p[f].mean(1)[:,0])[-48:]
i,j,l = f[sel].T
h = np.arange(242,290)
p = np.vstack([p,p[f[sel]].mean(1)])
f = np.vstack([np.delete(f,sel,axis=0),np.c_[i,j,h],np.c_[j,l,h],np.c_[l,i,h]])
shot = np.c_[np.eye(290,352),np.tile(np.eye(3).ravel(),(290,1))]
for Q in (np.eye(3),R):
    v = p@Q.T
    n = reg._compute_vertex_normals(v,f)
    alt = np.eye(4)
    alt[:3,:3] = Q@Rotation.from_rotvec([0,0,2*np.pi/3]).as_matrix()@Q.T
    assert_rigid(alt)
    m = ra._measure(alt,v,n,cKDTree(v),v,n,1.,cfg,{})
    o = run(v,f,v,n,scanbody=ra.ScanbodyFeatures(f,shot,shot,.1))
    print(o.status,o.reasons,m["target_coverage"],ra._energy(m)/ra._energy(o.metrics))
a = np.arange(40)[:,None]*2*np.pi/40
z = np.arange(50)[None,:]
P = np.stack(np.broadcast_arrays(5*np.cos(a+.31*z),5*np.sin(a+.31*z),z*.5),axis=-1).reshape(-1,3)
perm = np.random.default_rng(258).permutation(2000)
def grid(x): return ra._grid_sample(x,500,np.random.default_rng(257))
print([len(np.intersect1d(grid(P),b)) for b in (grid(P@R.T+[600,-500,624.5]),grid(P*7),perm[grid(P[perm])])])
```

## Kiểm tra độc lập
- Đối chiếu BSR `R_B_registration_safety_L3.md`, `functions.sqlite` tại 0x140b88580, 0x140939380, 0x140bad360 và wizard.xml trong output/7z. AREG_IOSCBCT.py cảnh báo sai lệch khi ICP tự chọn cặp, `registration.ts` giữ RMS tốt nhất. Các phép đo này không chứng minh phủ đủ cung hàm.
- Chạy qua `resource_guard.py --kind python --wait --`, 1 luồng, VTK Sequential. Pytest đúng 5 tệp và `slicer/ImplantVN/tests/test_reg*.py` đạt **192 passed, 1 skipped** trong 51,02 s. Venv thiếu VTK. Chạy riêng thân test `test_reg_step.py:182` trong PythonSlicer đạt, sai số cực đại 0,175904 ≤ 0,4 mm.
- Hai tệp Python đạt `AST_39_OK`. Portability 0 vi phạm, Windows readiness 257 tệp 0 phát hiện. `check_wp_gate.py --repo "$PWD" --wp V2-57 --base main` OK. `git merge-tree --write-tree main HEAD` sạch (main 713d37b, HEAD 17827a1).
- REAL_CASES · PythonSlicer không GUI, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `reg_step.propose_auto_registration` từ bundle cục bộ, cả hai `UNKNOWN`, transform None. Theo thứ tự số điểm, phủ điểm / spatial / effective, RMS (mm).
- real_lower · 66.776 điểm, 0,297637 / 0,311708 / 0,285152, 0,370315 mm.
- real_upper · 44.731 điểm, 0,350272 / 0,365854 / 0,347474, 0,363537 mm. Chỉ kiểm kỹ thuật, chưa nghiệm thu lâm sàng.
