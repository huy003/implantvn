"""Step 7 research drawer. Only the UI thread owns widgets and MRML nodes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import math
from threading import Event
from typing import Optional

from ivn.review import ReviewGraph

from ..logic import multi_implant_step as multi
from ..logic import papilla_platform_step as papilla_step
from ..logic.guide_export_step import mesh_from_model_node, points_from_markups_node
from ..logic.implant_edit import PlacementEditor, SlicerImplantScene
from ..logic.mrml_bridge import model_node_from_mesh_lps
from ..logic.real_sample import is_real_key

_LOG = logging.getLogger(__name__)
_PAPILLA_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="papilla-qc")


def _run_papilla_worker(
    sites,
    bone_labelmap,
    buccal_dir_lps,
    cancel_event,
    case_tag="step7_multi_implant",
):
    """Background worker: computes PapillaPlatformQC only (never touches MRML or ReviewGraph)."""
    if cancel_event is not None and cancel_event.is_set():
        return None
    return papilla_step.evaluate_multi_implant_papilla_platform_qc(
        sites,
        bone_labelmap=bone_labelmap,
        buccal_dir_lps=buccal_dir_lps,
        case_tag=case_tag,
        review_graph=None,
        include_diagnostics=False,
        cancel_event=cancel_event,
    )


# Visible examples from the V2-21 bench, filled only on an explicit simulation selection.
_LIMITS = (
    ("surface", "Khe trụ tối thiểu", 2), ("angle", "Phân kỳ tối đa (°)", 15),
    ("correction", "Lệch trục tối đa (°)", 8), ("sleeve", "Khe sleeve tối thiểu", .2),
    ("canal", "Khe ống tối thiểu", 1), ("sinus", "Khe xoang tối thiểu", 1),
    ("bone", "Thành xương tối thiểu", 1), ("budget", "Ngân sách sai số", .2),
)
_CAD = (
    ("bl", "Má – lưỡi", 6), ("md", "Gần – xa", 5.5), ("height", "Cao mão", None),
    ("width", "Rộng nối", 3), ("link_height", "Cao nối", 3.5),
    ("gingival", "Khe nướu tối thiểu", .1), ("occlusal", "Khe đối tối thiểu", .1),
    ("proximal", "Khe bên tối thiểu", .1), ("cement", "Khe xi măng", .08),
    ("wall", "Thành tối thiểu", 1.05), ("margin", "Khe viền tối đa", .35),
    ("contact", "Dải tiếp xúc từ 0 đến", .25), ("region", "Vùng khớp cắn", .6),
    ("cluster", "Bán kính cụm", .25), ("spacing", "Bước lưới SDF", .35),
)


class MultiImplantPanel:
    _papilla_future = None
    _papilla_cancel = None
    papilla_qc_bundle = None
    papilla_qc_error = None
    papilla_label = None

    def __init__(self, owner):
        import ctk
        import qt
        import slicer

        self.owner = owner
        self.session = owner.session
        self.editor = owner.editor
        self.bundle = self.session.demo_bundle
        self.mode = self.session.workflow_mode
        self.primary_pose = self.editor.current_pose
        self.step = multi.MultiImplantStep()
        self.preview_node = None
        self._papilla_future = None
        self._papilla_cancel = None
        self.papilla_qc_bundle = None
        self.papilla_qc_error = None
        self._observers = []
        self._disposed = False
        self._visible = True
        self.editors = {}
        self.sleeves = {}
        self.catalog = None
        self.fields = {}
        self.nodes = {}
        self.widget = qt.QWidget()
        layout = qt.QVBoxLayout(self.widget)
        self.timer = qt.QTimer(self.widget)
        self.timer.setInterval(75)
        self.timer.timeout.connect(self._finish)

        def note(parent, text):
            label = qt.QLabel(text)
            label.setWordWrap(True)
            label.setTextFormat(qt.Qt.PlainText)
            parent.addWidget(label)
            return label

        def combo(parent):
            box = qt.QComboBox()
            box.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(12)
            parent.addWidget(box)
            return box

        def button(parent, title, action):
            btn = qt.QPushButton(title)
            btn.clicked.connect(lambda _checked=False: self._guard(action))
            parent.addWidget(btn)
            return btn

        def node(parent, key, label, kind="Model"):
            note(parent, label)
            box = slicer.qMRMLNodeComboBox()
            box.nodeTypes = [f"vtkMRML{kind}Node"]
            box.selectNodeUponCreation = box.addEnabled = box.removeEnabled = False
            box.noneEnabled = True
            box.setMRMLScene(slicer.mrmlScene)
            box.setCurrentNode(None)
            box.connect("currentNodeChanged(vtkMRMLNode*)", self.invalidate)
            parent.addWidget(box)
            self.nodes[key] = box

        def inputs(parent, title, fields):
            group = ctk.ctkCollapsibleButton()
            group.text = title
            group.collapsed = True
            parent.addWidget(group)
            form = qt.QFormLayout(group)
            for key, label, _ in fields:
                field = qt.QLineEdit()
                field.setPlaceholderText("Bắt buộc")
                field.setMaximumWidth(100)
                field.textChanged.connect(self.invalidate)
                form.addRow(label, field)
                self.fields[key] = field

        note(layout, "Nháp ESTIMATED · CBCT_LPS (mm) · Không dùng điều trị. "
             "Chọn kit rồi sao chép vị trí và hướng trụ chính. Cỡ lấy từ catalog đã chọn. "
             "Đổi kit hoặc rời bước sẽ xóa danh sách nháp.")
        self.kit = combo(layout)
        self.kit.addItem("Chọn kit…", "")
        self.kit.addItem("Catalog tại máy", "local")
        if self.session.demo_mode and (is_real_key(self.bundle.case_key) or not self.session.is_real_case()):
            self.kit.addItem("sim-kit · MÔ PHỎNG V2-21", "simulation")
        self.kit.currentIndexChanged.connect(lambda _: self._guard(self._kit_changed))
        self.implant = combo(layout)
        self.sleeve = combo(layout)
        self.implant.currentIndexChanged.connect(self.invalidate)
        self.sleeve.currentIndexChanged.connect(self.invalidate)
        row = qt.QHBoxLayout()
        layout.addLayout(row)
        self.fdi = combo(row)
        for fdi in multi.arch(self.bundle.pathway):
            self.fdi.addItem(f"R{fdi}", fdi)
        self.add_button = button(row, "Thêm từ trụ chính", self._add)
        self.listing = qt.QListWidget()
        self.listing.setMaximumHeight(135)
        self.listing.currentRowChanged.connect(self._handles)
        layout.addWidget(self.listing)
        self.drag_selected = qt.QCheckBox("Dùng tay kéo cho trụ đang chọn")
        self.drag_selected.setChecked(True)
        self.drag_selected.toggled.connect(lambda _: self._handles(self.listing.currentRow))
        layout.addWidget(self.drag_selected)
        self.remove_button = button(layout, "Xóa trụ đang chọn", self._remove)
        self.order = note(layout, "Chọn một hàng để kéo trụ đó trong 3D/MPR.")
        node(layout, "axis", "3 mốc hướng lắp · gốc → phía chóp (+Z) → phía gần/xa (+X)", "MarkupsFiducial")
        node(
            layout,
            "buccal",
            "2 mốc hướng má ngoài (gốc → phía má, tùy chọn — để trống = chưa kiểm vách má)",
            "MarkupsFiducial",
        )
        inputs(layout, "Giới hạn đánh giá (mm, °)", _LIMITS)
        self.evaluate_button = button(layout, "Đánh giá các trụ", lambda: self._run(False))
        self.bridge_box = ctk.ctkCollapsibleButton()
        self.bridge_box.text = "Cầu ảo và kiểm va chạm"
        self.bridge_box.collapsed = True
        layout.addWidget(self.bridge_box)
        cad = qt.QVBoxLayout(self.bridge_box)
        note(cad, "Mão ảo cùng cỡ, kể cả nhịp giữa trụ. Dùng các lưới kín đã đăng ký "
             "với CBCT. Chỉ để trống răng kề khi không có răng bên đó.")
        node(cad, "centers", "Tâm từng đơn vị theo thứ tự trên", "MarkupsFiducial")
        node(cad, "samples", "Điểm thành trong Ti-base từng trụ", "MarkupsFiducial")
        for key, label in (("gingiva", "Nướu"), ("opposing", "Hàm đối"),
                           ("left", "Răng kề đầu"), ("right", "Răng kề cuối")):
            node(cad, key, label)
        inputs(cad, "Cỡ mão, nối và khe (mm)", _CAD)
        self.confirm = qt.QCheckBox("Xác nhận mốc và cỡ mão ảo cho bản nháp")
        self.confirm.toggled.connect(lambda _: self._guard(self._confirmation_changed))
        cad.addWidget(self.confirm)
        self.preview_button = button(cad, "Xem trước cầu phục hình (ESTIMATED)", lambda: self._run(True))
        self.cancel_button = button(layout, "Hủy / xóa kết quả", self.invalidate)
        self.status = note(layout, "")
        self.papilla_label = note(layout, "")
        self.report = qt.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(180)
        layout.addWidget(self.report)
        self._sync()

    def same_context(self):
        s = self.session
        return (not self._disposed and s.demo_bundle is self.bundle and self.owner.editor is self.editor
                and self.editor.gate is s.gate and s.current_step == 7 and s.workflow_mode == self.mode
                and s.layers.mode == "clinician"
                and getattr(s.gate, "is_intake_blocked", None) is False
                and self.editor.edit_blocker() is None)

    def active(self):
        return self.same_context() and not self.owner.multi_box.collapsed

    def show_drafts(self, visible):
        if self._visible == visible:
            return
        self._visible = visible
        if not visible:
            self.invalidate()
        for editor in self.editors.values():
            editor.scene.set_model_visible(visible)
        self._handles(self.listing.currentRow)

    def _guard(self, action):
        if not self.active():
            return
        try:
            action()
        except Exception as exc:
            self.invalidate()
            self.status.setText(f"BLOCKED · {exc}")

    def _catalog_ready(self):
        """Add needs a catalog with at least one implant and one sleeve component."""
        catalog = self.catalog
        if not isinstance(catalog, dict):
            return False
        items = catalog.get("items")
        components = catalog.get("components")
        if not isinstance(items, (list, tuple)) or not isinstance(components, (list, tuple)):
            return False
        return bool(
            items
            and all(isinstance(item, dict) for item in items)
            and any(isinstance(c, dict) and c.get("component") == "sleeve" for c in components)
        )

    def _sync(self):
        idle = self.step.future is None and getattr(self, "_papilla_future", None) is None
        count = len(self.editors)
        self.add_button.setEnabled(count < 6 and self._catalog_ready())
        self.remove_button.setEnabled(count > 0)
        self.evaluate_button.setEnabled(idle and count >= 2)
        self.preview_button.setEnabled(idle and count >= 2 and self.confirm.checked)
        self.cancel_button.setEnabled(
            not idle
            or self.step.result is not None
            or getattr(self, "papilla_qc_bundle", None) is not None
            or getattr(self, "papilla_qc_error", None) is not None
        )

    def _confirmation_changed(self):
        if self.confirm.checked:
            for box in self.nodes.values():
                node = box.currentNode()
                if node is not None:
                    self._watch(node)
            self._sync()
        else:
            self.invalidate()

    def _kit_changed(self):
        self._clear_rows()
        self.catalog = None
        self.implant.clear()
        self.sleeve.clear()
        simulated = self.kit.currentData == "simulation"
        for key, _, example in _LIMITS + _CAD:
            self.fields[key].setText(str(example) if simulated and example is not None else "")
        if not self.kit.currentData:
            self._sync()
            return
        self.catalog = multi.simulation_catalog() if simulated else multi.local_catalog()
        for item in self.catalog["items"]:
            self.implant.addItem(f"{item['ref']} · Ø{item['diameter_mm']} × {item['length_mm']} mm", item["ref"])
        for sleeve in self.catalog["components"]:
            if sleeve["component"] == "sleeve":
                self.sleeve.addItem(f"Sleeve {sleeve['ref']} · Ø{sleeve['outer_diameter_mm']} mm", sleeve["ref"])
        self.status.setText("Kit " + self.catalog["drill_kit"]["kit_ref"] + " · " + self.catalog["catalog_version"])
        self._sync()

    def _add(self):
        import qt

        fdi = self.fdi.currentData
        if fdi in self.editors or len(self.editors) >= 6:
            raise ValueError("Chọn FDI chưa có trong danh sách, tối đa 6 trụ")
        self.invalidate()
        item = next(i for i in self.catalog["items"] if i["ref"] == self.implant.currentData)
        pose = self.editor.current_pose.replaced(catalog_ref=item["ref"], diameter_mm=item["diameter_mm"],
                                                 length_mm=item["length_mm"])
        scene = SlicerImplantScene(None, None, pose)
        self.editors[fdi] = PlacementEditor(
            self.editor.ctx, self.session.gate, pose, scene=scene, preview_only=True,
            actor_provider=lambda: "", timer_factory=qt.QTimer, step_available=lambda _: self.active(),
            on_change=lambda: self._moved(fdi))
        self.sleeves[fdi] = self.sleeve.currentData
        scene.model_node.SetName(f"R{fdi} · ESTIMATED")
        scene.model_node.GetDisplayNode().SetColor(.95, .62, .15)
        self.listing.addItem(self._label(fdi))
        self.listing.setCurrentRow(len(self.editors)-1)
        self._update_order()

    def _label(self, fdi):
        pose = self.editors[fdi].current_pose
        xyz = ", ".join(f"{n:.2f}" for n in pose.platform_lps)
        return (f"R{fdi} · {pose.catalog_ref} · {self.sleeves[fdi]} · {self.catalog['drill_kit']['kit_ref']}"
                f"\nLPS ({xyz})")

    def _update_order(self):
        if len(self.editors) >= 2:
            teeth = multi.span(self.bundle.pathway, self.editors)
            self.order.setText("Thứ tự tâm mão · " + " → ".join(f"R{n}" for n in teeth))
        else:
            self.order.setText("Chọn một hàng để kéo trụ đó trong 3D/MPR.")
        self._handles(self.listing.currentRow)
        self._sync()

    def _handles(self, row):
        selected = self.active() and row >= 0 and self.drag_selected.checked
        enabled = bool(self.owner.handles_check.checked)
        for index, ed in enumerate(self.editors.values()):
            ed.scene.set_handles_visible(enabled and selected and index == row)
        if self.owner.editor is self.editor and self.editor.scene is not None:
            self.editor.scene.set_handles_visible(enabled and not selected and self.owner._handles_allowed(self.editor))

    def _moved(self, fdi):
        if fdi in self.editors:
            self.invalidate()
            self.listing.item(tuple(self.editors).index(fdi)).setText(self._label(fdi))

    def _remove(self):
        row = self.listing.currentRow
        if row >= 0:
            self.invalidate()
            fdi = tuple(self.editors)[row]
            self.editors.pop(fdi).dispose()
            del self.sleeves[fdi]
            self.listing.takeItem(row)
            self._update_order()

    def _clear_rows(self):
        self.invalidate()
        while self.editors:
            self.editors.popitem()[1].dispose()
        self.sleeves.clear()
        self.listing.clear()
        self._update_order()

    def _watch(self, node):
        if node is None or node.GetScene() is None or node is self.preview_node:
            raise ValueError("Chọn đầy đủ mốc và lưới của ca đang mở")
        if any(watched is node for watched, _ in self._observers):
            return node
        for name in ("PointModifiedEvent", "PointAddedEvent", "PointRemovedEvent",
                     "PointPositionDefinedEvent", "PointPositionUndefinedEvent",
                     "MeshModifiedEvent", "TransformModifiedEvent"):
            event = getattr(node, name, None)
            if event is not None:
                self._observers.append((node, node.AddObserver(event, self.invalidate)))
        return node

    def _points(self, key, minimum):
        node = self._watch(self.nodes[key].currentNode())
        points = points_from_markups_node(node, minimum=minimum)
        if len(points) != node.GetNumberOfControlPoints():
            raise ValueError("Còn mốc chưa đặt")
        return points

    def _mesh(self, key):
        return mesh_from_model_node(self._watch(self.nodes[key].currentNode()))

    def _run(self, preview):
        if preview and not self.confirm.checked:
            raise ValueError("Cần xác nhận mão ảo")
        self._reset_result()
        if self.kit.currentData == "local" and self.catalog != multi.local_catalog():
            raise ValueError("Catalog đã đổi. Chọn lại kit và vị trí trụ.")
        values = {}
        for key, label, _ in _LIMITS + (_CAD if preview else ()):
            try:
                values[key] = float(str(self.fields[key].text).replace(",", "."))
                if not math.isfinite(values[key]):
                    raise ValueError
            except ValueError:
                raise ValueError(f"Kiểm tra ô {label}") from None
        kit_ref = self.catalog["drill_kit"]["kit_ref"]
        rows = tuple(multi.Draft(fdi, ed.current_pose, kit_ref, self.sleeves[fdi])
                     for fdi, ed in self.editors.items())
        frame = multi.insertion_frame(self._points("axis", 3))
        wax = None
        if preview:
            wax = multi.WaxUp(self._points("centers", 2), self._points("samples", 2),
                              self._mesh("gingiva"), self._mesh("opposing"),
                              tuple(self._mesh(k) for k in ("left", "right") if self.nodes[k].currentNode()),
                              bool(self.confirm.checked))
        ctx = self.editor.ctx
        request = multi.AssessmentRequest.for_session(
            self.session, self.bundle, ctx, rows, self.catalog, frame, values, wax)
        self._submitted_canal = (request.clinician_canal, request.clinician_canal_error)
        self.step.start(request)
        self.status.setText("Đang đánh giá · An toàn UNKNOWN")
        self.timer.start()
        self._start_papilla_qc(ctx)
        self._sync()

    def _start_papilla_qc(self, ctx):
        """Submit optional decoupled papilla & crestal platform QC after primary timer starts."""
        try:
            sites = tuple((int(fdi), ed.current_pose) for fdi, ed in self.editors.items())
            if not sites:
                raise ValueError("no_sites")
            buccal_dir = None
            buccal_box = getattr(self, "nodes", {}).get("buccal")
            if buccal_box is not None and buccal_box.currentNode() is not None:
                pts = self._points("buccal", 2)
                if len(pts) != 2:
                    raise ValueError("buccal_points_must_be_2")
                buccal_dir = tuple(float(c) for c in (pts[1] - pts[0]))
            bone_lm = multi.anatomy(self.bundle, ctx).bone
            if bone_lm is None:
                raise ValueError("missing_bone_labelmap")
            cancel_event = Event()
            self._papilla_cancel = cancel_event
            self.papilla_qc_bundle = None
            self.papilla_qc_error = None
            self._papilla_future = _PAPILLA_EXECUTOR.submit(
                _run_papilla_worker,
                sites,
                bone_lm,
                buccal_dir,
                cancel_event,
                "step7_multi_implant",
            )
        except Exception:
            self._papilla_future = None
            self._papilla_cancel = None
            self.papilla_qc_bundle = None
            self.papilla_qc_error = "QC_UNAVAILABLE"
            if getattr(self, "papilla_label", None) is not None:
                self.papilla_label.setText(
                    papilla_step.format_papilla_platform_qc_status(
                        None, error_code="QC_UNAVAILABLE"
                    )
                )

    def _stop_timer_if_idle(self):
        step_future = getattr(getattr(self, "step", None), "future", None)
        if step_future is None and getattr(self, "_papilla_future", None) is None:
            timer = getattr(self, "timer", None)
            if timer is not None:
                timer.stop()

    def _apply_papilla_to_report_and_preview(self):
        bundle = getattr(self, "papilla_qc_bundle", None)
        err = getattr(self, "papilla_qc_error", None)
        if bundle is not None:
            pap_text = papilla_step.format_papilla_platform_qc_status(bundle)
            raw_status = bundle.get("status") if isinstance(bundle, dict) else None
            pap_status = raw_status if raw_status in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"
        elif err is not None:
            pap_text = papilla_step.format_papilla_platform_qc_status(None, error_code=err)
            pap_status = "UNKNOWN"
        else:
            return
        report = getattr(self, "report", None)
        if report is not None:
            to_plain = getattr(report, "toPlainText", None)
            cur = to_plain() if callable(to_plain) else getattr(report, "plainText", "")
            if cur is None:
                cur = ""
            if pap_text not in cur:
                report.setPlainText((cur + "\n" + pap_text) if cur else pap_text)
        preview_node = getattr(self, "preview_node", None)
        if preview_node is not None:
            try:
                preview_node.SetAttribute("ImplantVN.PapillaPlatformQCStatus", pap_status)
            except Exception as exc:
                _LOG.warning("MultiImplantPanel: failed to tag preview_node papilla status (%s)", type(exc).__name__)

    def _cancel_papilla(self):
        cancel_ev = getattr(self, "_papilla_cancel", None)
        self._papilla_cancel = None
        if cancel_ev is not None:
            cancel_ev.set()
        pf = getattr(self, "_papilla_future", None)
        self._papilla_future = None
        if pf is not None:
            pf.cancel()
        self.papilla_qc_bundle = None
        self.papilla_qc_error = None
        if getattr(self, "papilla_label", None) is not None:
            self.papilla_label.setText("")

    def _finish(self):
        if not self.active() or self.primary_pose != self.editor.current_pose:
            self.invalidate()
            return
        submitted = getattr(self, "_submitted_canal", None)
        if submitted is not None:
            live_path, live_error = multi.resolve_clinician_canal(
                getattr(self.bundle, "pathway", ""),
                session=self.session,
                ctx=getattr(self.editor, "ctx", None),
            )
            if live_path is not submitted[0] or live_error != submitted[1]:
                self.invalidate()
                return
        self._guard(self._publish)
        if getattr(self, "_papilla_future", None) is not None:
            self._guard(self._publish_papilla)

    def _publish_papilla(self):
        """Collect decoupled papilla QC result on UI thread; safe no-op on bare instances."""
        pf = getattr(self, "_papilla_future", None)
        if pf is None or not pf.done():
            return
        self._papilla_future = None
        cancel_ev = getattr(self, "_papilla_cancel", None)
        self._papilla_cancel = None
        if cancel_ev is not None and cancel_ev.is_set():
            self._stop_timer_if_idle()
            return
        try:
            worker_bundle = pf.result()
            if worker_bundle is None:
                self._stop_timer_if_idle()
                return
            session = getattr(self, "session", None)
            rg = getattr(getattr(session, "gate", None), "graph", None)
            rg_clean = rg if type(rg) is ReviewGraph else None
            bundle = papilla_step.attach_papilla_platform_qc_diagnostics(
                worker_bundle,
                case_tag="step7_multi_implant",
                review_graph=rg_clean,
            )
            pap_text = papilla_step.format_papilla_platform_qc_status(bundle)
            self.papilla_qc_bundle = bundle
            self.papilla_qc_error = None
        except Exception:
            self.papilla_qc_bundle = None
            self.papilla_qc_error = "QC_UNAVAILABLE"
            pap_text = papilla_step.format_papilla_platform_qc_status(
                None, error_code="QC_UNAVAILABLE"
            )
        if getattr(self, "papilla_label", None) is not None:
            self.papilla_label.setText(pap_text)
        if getattr(getattr(self, "step", None), "result", None) is not None:
            self._apply_papilla_to_report_and_preview()
        self._stop_timer_if_idle()
        if hasattr(self, "editors") and hasattr(self, "add_button"):
            self._sync()

    def _publish(self):
        result = self.step.collect()
        if result is None:
            return
        self._stop_timer_if_idle()
        if self.kit.currentData == "local" and self.catalog != multi.local_catalog():
            raise ValueError("Catalog đã đổi")
        bridge = result.bridge
        bridge_qc = getattr(result, "bridge_qc", None)
        bridge_qc_error = getattr(result, "bridge_qc_error", None)
        qc_status: Optional[str] = None
        if bridge_qc is not None or bridge_qc_error is not None:
            if bridge_qc:
                for item in bridge_qc:
                    if (
                        item.status != "ESTIMATED"
                        or item.review_status != "draft_ai"
                        or item.requires_doctor_confirmation is not True
                    ):
                        raise ValueError("QC cầu thiếu nhãn ESTIMATED/draft_ai hoặc xác nhận bác sĩ")
            summary = multi.bridge_and_tibase_biomechanics_summary(bridge_qc=bridge_qc or None)
            if bridge_qc_error is not None or summary["overall_status"] == "UNKNOWN":
                qc_status = "UNKNOWN"
            else:
                qc_status = str(summary["bridge_status"])
        if bridge is not None:
            if not result.path.compatible or bridge.status != "ESTIMATED" or not bridge.requires_doctor_confirmation:
                raise ValueError("Cầu thiếu nhãn nghiên cứu hoặc hướng lắp không hợp lệ")
            self.preview_node = model_node_from_mesh_lps(
                bridge.vertices_lps, bridge.faces, name="Cầu ảo · ESTIMATED", color_rgb=(1., .83, .48), opacity=.85)
            self.preview_node.SetSaveWithScene(False)
            self.preview_node.SetAttribute("ImplantVN.Status", "ESTIMATED")
            self.preview_node.SetAttribute("ImplantVN.Blocked", str(result.blocked))
            if qc_status is not None:
                self.preview_node.SetAttribute("ImplantVN.BridgeQCStatus", qc_status)
                preset_src = getattr(result, "bridge_qc_preset_source", None)
                if preset_src is not None:
                    self.preview_node.SetAttribute("ImplantVN.PresetSource", str(preset_src))
        self.report.setPlainText(multi.describe(result))
        qc_suffix = ""
        if qc_status == "UNKNOWN":
            qc_suffix = " · QC cầu: UNKNOWN (không chứng nhận được)"
        elif qc_status is not None:
            qc_suffix = f" · QC cầu: {qc_status}"
        self.status.setText(
            ("BLOCKED · " if result.blocked else "")
            + "ESTIMATED · Chỉ xem hình học, chưa duyệt."
            + qc_suffix
        )
        if (
            getattr(self, "papilla_qc_bundle", None) is not None
            or getattr(self, "papilla_qc_error", None) is not None
        ):
            self._apply_papilla_to_report_and_preview()
        self._sync()

    def _reset_result(self):
        self.timer.stop()
        self._cancel_papilla()
        self.step.invalidate()
        for node, tag in self._observers:
            node.RemoveObserver(tag)
        self._observers.clear()
        old, self.preview_node = self.preview_node, None
        if old is not None and old.GetScene() is not None:
            SlicerImplantScene._remove_owned_node(old)
        self.report.clear()
        self.status.clear()

    def invalidate(self, *_):
        if self._disposed:
            return
        self._reset_result()
        self.confirm.blockSignals(True)
        self.confirm.setChecked(False)
        self.confirm.blockSignals(False)
        self._sync()

    def dispose(self):
        self._cancel_papilla()
        self._clear_rows()
        self._disposed = True
        self.step.dispose()
        self.widget.hide()
        self.widget.deleteLater()
