VERDICT: FAIL

# AUDIT-V256 · Kiểm chéo độc lập Wave 7

**Đề nghị chặn tích hợp `6ea7b45`.** Theo mức của hồ sơ vòng 2, còn phản ví dụ ở 4 mục P0, 5 mục P1 và 2 mục P2. PN-7 đạt trên các biên đã thử. Số đếm theo ID, gồm cả các ca biên mở rộng ngoài test của tác giả.
So sánh `689631e..6ea7b45` trên `team/AUDIT-V256`. Bốn tệp thay đổi (+2013/−251) gồm hai module, test V2-56 và DONE. Kiểm toán chỉ thêm báo cáo này.

## P0 cần xử lý trước

- **S-1 · `ivn/sinus.py:1359–1417`.** Sàn `x+z=24`, trục RBH +Z, platform trùng site. Trục implant nghiêng 2.5° có dot 0.999048, qua chốt 0.999. Tia cũ báo `UNKNOWN` nhưng hàm trả **0.0 mm**. Trục mới vượt sàn `11.7−12/(sin α+cos α)=0.191059 mm`. Đo lại đúng trục cũng gặp sàn ở 11.632363 < 11.7 mm. Cần chứng nhận trên chính tia đó hoặc trả None.
- **S-2 · `sinus.py:294–315,1156–1188`.** Khí trong/ngoài ROI −950/−700 cùng dưới ngưỡng −500, thông 6 láng giềng tới biên. Truyền kết quả phân đoạn giữ `True, None`. Qua `LabelMap` như `slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py:295–312`, hàm suy ngưỡng từ max khí trong ROI (−950), mất cờ và RBH ghi **False**, phép đo 1D trả **0.0 mm**. Cần giữ ngưỡng và cờ qua đường gọi này. UI kiểm trụ riêng.
- Cùng lỗi với site (0,0,−3), trục +Z trên sáu tư thế của khối 65³, bước 0.5 mm, tâm tại gốc. Trong |x|, |y| ≤ 5, chia lớp −900/850/−950/−700 theo z tại −2.01, 2.01, 6.01 mm, nền 100, ROI ±6 theo XY và [−9,6] theo Z. Euler xyz (0,0,0), (14,8,12), (31,−11,42), (0,±90,0), (90,0,0) đều chọn khí trên bản xương. Đổi −700 về −950 giữ cờ cả 6/6.
- S-2 còn chọn nhầm khoang khi có hai bản xương. Trong probe bên dưới đặt `d[33:,6:42,6:42]=-950`, thêm `d[2:5,6:42,6:42]=850`. Z trung bình khí chọn từ 14.25 xuống **5.0 mm** dưới mào z=8, mất cờ. Tại `sinus.py:564–603`, cả hai khoang đều có xương phía dưới nên khoang lớn thắng.
- **PN-1 · `ivn/pano.py:1945–1974`.** R_min=2.1842 < 8 mm. Một cầu r=0.8 mm tâm (0,−16,0) thành **hai** dải cột 78–80 và 83–86 dù `caustic_clamped=True`. Hai đỉnh 2000, hai cột giữa chỉ 1.2 và 5.0. Dùng cùng quy tắc tách khoảng >2 cột như test V2-56. Đổi y thành −17.2/−11.5 cho 1/0 dải.
- Kiểm trực tiếp J trên cung V với 201 mẫu, ds=1, trường GV=y. MIP cột 41 nhận −16.497057 ứng với d=−2. Với X(s,d)=γ(s)+dN(s) nội suy PCHIP và chuẩn hóa N như renderer, sai phân giữa bước 1e−5 cho `det(X_s,N)|d=-2 / det(X_s,N)|d=0 = −0.021716` tại s=41, dưới 0.05. Sai phân trên lưới cột bỏ sót nếp gấp của ánh xạ thật.
- **PN-2 · `pano.py:3218–3243`.** Yaw 22°, 45° riêng giữ FDI. Euler (17,35,45)° và t=(600,0,800) mm làm cùng thành phần thứ sáu **11 → 21**, chuỗi 16…11,21…26 thành 15…11,21…27. Cả hai lần `status=ok`, đường giữa chỉ lệch 5.02e−8 mm. Tâm răng vẫn chiếu theo XY thế giới nên cần chuyển cả phép chiếu sang khung cung. Yaw 90° vẫn bị từ chối ở dòng 1121.

### Mã tái hiện bốn P0 từ gốc worktree

Đã chạy nguyên đoạn này với Python 3.14.6 và PythonSlicer 3.9.10. Cả hai cho cùng bốn phản ví dụ. Chỉ số cột tính từ 0, tọa độ CBCT_LPS tính bằng mm.

```python
import numpy as np, ivn
from pathlib import Path
from scipy.spatial.transform import Rotation
from ivn import frames, sinus as s, pano as p
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap as LM
assert Path(ivn.__file__).resolve() == Path.cwd() / "ivn/__init__.py" and Path.cwd().name == "AUDIT-V256"
def vol(d,A):
    return Volume(d,A,tuple(np.linalg.norm(A[:3,:3],axis=0)),"audit")
Z = (0.,0.,1.)
def rbh(b,h,v,site,u=Z):
    return s.residual_bone_height(LM(b,v.affine),h,v,site_lps=site,axis_lps=u,error_budget_mm=.5)
A = np.diag([.25,.25,.25,1.])
k,j,i = np.ogrid[:100,:92,:100]
inside = (i>=8)&(i<=80)&(j>=8)&(j<=80)
bone,air = inside&(k>=16)&(k+i<=96), inside&(k+i>96)&(k<94)
v = vol(np.where(bone,900,np.where(air,-900,0)).astype(np.int16),A)
site,alpha = (8,11,4),np.deg2rad(2.5)
u = (np.sin(alpha),0.,np.cos(alpha))
r = rbh(bone,LM(air,A),v,site)
print("S-1",r.provenance["rbh_status"],s.implant_sinus_protrusion_mm(r,site,u,11.7),11.7-12/sum(u))
A = np.diag([.5,.5,.5,1.])
d = np.full((48,48,48),100,np.int16)
d[:16,6:42,6:42],d[16:25,6:42,6:42] = -900,850
d[25:33,6:42,6:42],d[33:,6:42,6:42] = -950,-700
v = vol(d,A)
g = s.segment_sinus_roi(v,((4,4,1),(19,19,16)),bone_threshold=500.,air_threshold=-500.)
for h in (g,LM(g.air_mask,A)):
    r = rbh(g.bone_mask,h,v,(12,12,7))
    print("S-2",type(h).__name__,r.provenance["truncated_sinus"],s.implant_sinus_protrusion_mm(r,(12,12,8),Z,3.))
C = p.PanoConfig(3,200,.5,.5,16.,.5,-1.,1.,"mip",5,.6,1.6,1.5,10.)
V = np.array([[-22,15],[-12,-4],[-4,-16],[0,-18.5],[4,-16],[12,-4],[22,15]])
arc = p.fit_arch_curve(np.c_[V,np.zeros(7)],config=C)
A[:3,3] = [-34,-34,-2]
k,j,i = np.ogrid[:9,:137,:137]
d = np.where((.5*i-34)**2+(.5*j-18)**2+(.5*k-2)**2<=.8**2,2000,0).astype(np.int16)
im = p.render_panoramic(vol(d,A),arc,config=C)
print("PN-1",im.provenance["caustic_clamped"],np.flatnonzero(im.image[2]>500))
C = p.PanoConfig(3,201,.5,.5,10.,.5,-10.,20.,"mip",5,.6,1.6,1.5,10.)
A[:3,3] = [-32,-32,-12]
q = np.linspace(-2.,2.,11)
cp = np.c_[22*np.sin(q),-22*np.cos(q),0*q]
m = np.zeros((70,129,129),bool)
for a in .15*np.arange(-11,12,2):
    i,j = np.rint(2*(22*np.array([np.sin(a),-np.cos(a)])+32)).astype(int)
    m[38:43,j-2:j+3,i-2:i+3] = True
for ang,t in [((0,0,0),(0,0,0)),((17,35,45),(600,0,800))]:
    M = np.eye(4)
    M[:3,:3],M[:3,3] = Rotation.from_euler("xyz",ang,degrees=True).as_matrix(),t
    frames.assert_rigid(M)
    v = vol(np.zeros(m.shape,np.int16),M@A)
    a = p.fit_arch_curve(cp@M[:3,:3].T+t,config=C,arch_jaw="upper",volume=v)
    f = p.assign_fdi_numbers(LM(m,M@A),v,a,config=C)
    print("PN-2",a.midline_s_mm,f.status,[d.fdi for d in f.detections])
```

## P1 còn lại

S-4 đạt ở hàm riêng, PN-3 đạt với kích thước chia hết cho bước và PN-5 đạt với lát coronal. Mức P1 dưới đây áp dụng cho phần còn thiếu trong phép đo đầu ra theo phạm vi của hồ sơ vòng 2.

| ID và vị trí | Phép thử và kết quả |
|---|---|
| S-3 · `sinus.py:1462–1488` | Hộp IJK qua 6 phép quay, không ném lỗi giả, cả hai UB khớp 3.366025405 mm trong 3e−13. **Ngay biên `rd=R+ρ`**, so sánh trực tiếp thay đổi tập ô bị loại. UB toàn trụ 3.366025405 → 6.098076212 mm, UB sàn đầu 3.366025405 → 8.366025405 mm, vượt 1e−10. |
| Tái hiện S-3 | A=I, mask bool (27,15,15) ban đầu rỗng, bật `[4:13,1:14,1:14]`. Tắt đúng `[8,8,11]` để thử tiếp xúc. Platform (9−√3/2,7.5,5), trục +Z, L=10, R=1.5. Quay đồng thời affine, điểm và trục theo xyz (35,45,25)°, dịch điểm và gốc (360,−480,800). Không tắt voxel thì hai UB giữ nguyên. |
| S-4 · `sinus.py:1204,1273,1282` | Hàm chiếu đúng `0.5‖Aᵀu‖₁`, X/Y/Z cho 0.1/0.1/1 mm, u=(.6,.8,0) cho .14 mm kể cả sau quay. **Giá trị mới chỉ xuất hiện trong provenance**. `discretization_mm` mà `planner.py:1895`, `decision/adapter.py:681` dùng vẫn 1 mm cho tia X. |
| Tái hiện S-4 | Bước (.2,.2,2), nền 0 (15,50,80), xương 900 tại `[2:-2,6:-6,10:55]`, khí −950 tại `[2:-2,6:-6,55:70]`. Site (1,6,10), +X, budget .5. RBH 9 mm, UNKNOWN. Phân biệt sai số hướng với chứng nhận 8 đỉnh K11, không suy ra được phép nới K11. |
| PN-3 · `pano.py:2182–2185,2230` | Dùng q của PN-2, z=3sin(2q)+4cos(q). Độ dài 3D/XY 90.615510/87.995855 mm, sai số trực chuẩn Bishop ≤4.45e−16. Lát tại các mẫu 20,100,177 trên GV=x+2y+3z khớp trong 2e−6. Nhưng với rộng/cao 10.2/16.3, bước yêu cầu .5 mm, `extract_cross_sections` ghi .5 dù bước thực u/v là **.510000/.493939 mm** do làm tròn rồi linspace. |
| PN-4 · `pano.py:1881–1896` | Cung PN-2 đặt z=5, cửa sổ [−10,20], lưới .5 mm gốc (−32,−32,−15), shape (91,129,129), GV=z. Dịch affine và cung +1000 Z, giữ voxel. Hàng đầu/cuối từ 20/−10 thành **25/−5** vì đổi `world_lps` sang `arch_relative`. Với y_min=−26.25 và nền −670, MIP và mean đều giữ −670 khi che 2074 mẫu, `fov_clipped_slab=True`. |
| PN-5 · `pano.py:1009–1035,3389` | Hoán vị axial ↔ coronal đúng cả MIP, median và seed. Lát xiên vẫn bỏ qua `_aligned`. Lưới 129³ bước .5 tâm O, GV=800 khi abs(x)≤6.01, abs(y+12)≤2.01, abs(z)≤1.01, ngoài bằng 0. Control (−15,0,0),(0,−20,0),(15,0,0). Xoay lưới 38° quanh X rồi lấy mẫu lại cùng trường LPS. MIP từ (0,−12,0) thành **(0,−15.182,4.001)** dù tâm khối chỉ lệch <.006 mm. |

## P2 và đối chứng

- **S-5** · `sinus.py:238–241` cho 32/4 voxel ở bước (.2,.2,.2)/(.2,.2,2). Lưới 49³ bước .5 tâm O, ROI ±6, nền 0, xương 900 tại `[22:25,20:29,20:29]` và `[18,24,24:26]`, khí −900 tại `[26:29,20:29,20:29]`. Xoay lưới xyz (35,45,25)° làm det 0.12500000000000003 → 0.12499999999999992. `ceil(.25/det)` từ 2 thành 3, xóa đảo đúng .25 mm³.
- **PN-6** · `pano.py:902–925`. Tia ngang −2e9 đạt (57,60). Tia xiên cùng đường y=20+x/5 từ (105,41) đến (0,20) hoặc (−2000000000,−399999980) cho (57,31) và (20.5,24). Nhánh xa dùng rint, nhánh gần cắt phần lẻ. Ảnh int16 120² nền 0, x=10…99, đặt `I[20+x//5,x]=600+600*((x//5)%2)` nếu `(x<30 and x%5<2) or (x>=80 and x%5>=3)`.
- **PN-7** · Cung PN-4, ds=L/128 và ±1 ULP đều 129 cột, bước nhỏ nhất 0.6875281825994 mm. PN-1 không tự giao ở ba cung gấp khúc (±28,22),(±5,−18),(±a,−19.8) sắp theo X, a=4.2/4.5/4.8. Min Y=−19.8.
- **S-1 đối chứng** · Lệch ngang .001001 hoặc 5 mm và R=.01 thiếu mask/vol đều ném SinusError. Tại x=13, R=2, L=10 có đủ mask/vol, UB=10 ≥ 5 mm. Xương một lát dày 2 mm, bước XY .2, UNKNOWN cho None.

## Ca mẫu BlueSky tại chỗ và kiểm tra bắt buộc

- PythonSlicer 3.9.10, NumPy 1.26.4, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, không GUI. Từ `IMPLANTVN_DEMO_BUNDLE_DIR`, lấy 7 trung vị theo góc P3–P97 của `teeth_target_from_bundle`. 200 mẫu, ds=dz=.5, slab 10 bước 1, MIP [−10,20]. Cả hai ca yaw 22° giữ nhãn, lệch đường giữa ≤2.14e−14 mm. Lát giữa 33×21 giữ nguyên khi dịch Z.
- `real_lower` 61×151, giữa 42.521353 mm, 3 phát hiện. Dịch +1000 Z chênh ảnh tối đa 0 GV. `real_upper` 61×167, giữa 39.205064 mm, 2 phát hiện. Cùng phép dịch chênh **7008.0454 GV**, số mẫu cắt 1479 → 2345. Đây là kiểm tra bất biến, chưa xác nhận đúng số răng.
- `real_upper` chọn cột nhiều khí <−400 phía trên voxel maxilla đầu, ngưỡng 300/−400. ROI XY ±12, Z [−18,+14] quanh mào chọn khí cao hơn 11.454 mm trung bình. ROI Z [−2,+22], mask maxilla, site dưới mào 1 mm, RBH 4.9 UNKNOWN. **Cờ True → False** qua LabelMap. Lệch 5 mm bị chặn.
- Quay xyz (31,−27,43)°, t=(600,0,800), tại mào R=1, L=4.4, UB toàn trụ 3.256217784 mm (Δ<5e−15), UB sàn đầu 4.4 cả hai. Lệch 5 mm R=2 thiếu đoạn chứng nhận ở cả hai tư thế, SinusError.
- `ivn.__file__=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V256/ivn/__init__.py`. Mọi pytest và PythonSlicer qua `resource_guard.py --kind python --wait`, giới hạn một luồng, VTK Sequential. `pytest -q -n 1` trên test V2-56, sinus_extra, pano_extra cho **34 passed in 24.30s**. Hai đường dẫn `tests/test_{sinus,pano}.py` không tồn tại. Không chạy toàn bộ suite.
- `AST_39_OK` cả 3 tệp Python thay đổi. `check_portability.py` 0 lỗi, `check_windows_readiness.py ivn slicer scripts` 257 tệp 0 phát hiện, `check_wp_gate.py --repo "$PWD" --wp V2-56 --base main` OK. Chưa chạy trên Windows hay nghiệm thu lâm sàng.
- Đối chiếu `~/Desktop/blue` gồm `x/kb/K5_sinus_graft_bone_dossier.md`, `x/kb/findings/R_C_seg_bone_L3.md`, `x/tech/functions.sqlite` BSP 0x140d4e2d0, 0x140835920, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml`, `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}`.
- Trong `~/Desktop/implant/opensource`, đối chiếu `Dental-CBCT-Viewer/src/core/{archCurve,cprMath,cprEngine,archDetect}.ts`, `dentistry-implant-planner/dentistry/ridge.py:385–404`, `ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:46–51`. BSR và OSS hỗ trợ đối chiếu phép quét và thể tích voxel. Kết luận dựa trên hình học, cờ FOV và phép đổi hệ độc lập.
