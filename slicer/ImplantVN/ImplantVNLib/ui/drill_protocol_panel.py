"""Read-only preview. Call clear on a case/pose change and dispose before teardown."""
from __future__ import annotations

from ivn.drill_protocol import build_drill_stop_mesh, build_drilling_sequence
from ivn.drill_sequence_qc import DrillSequenceQCError
from ivn.guide import GuideError
from ivn.phi_f06_guard import PhiF06GuardError
from ivn.report_data import build_drill_protocol_table
from ..logic.drill_sequence_qc_step import (
    DrillSequenceQCStepError,
    evaluate_drilling_sequence_with_preset,
    format_drill_sequence_qc_status,
)
from ..logic.mrml_bridge import model_node_from_mesh_lps


class DrillProtocolPanel:
    _selection_signal = "currentCellChanged(int,int,int,int)"

    def __init__(self, parent=None, *, qc_preset_path=None):
        import qt

        self.widget = qt.QWidget(parent) if parent is not None else qt.QWidget()
        layout = qt.QVBoxLayout(self.widget)
        self.status = qt.QLabel()
        self.status.setTextFormat(qt.Qt.PlainText)
        self.status.setWordWrap(True)
        self.table = qt.QTableWidget()
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(False)
        self.table.verticalHeader().hide()
        layout.addWidget(self.status)
        layout.addWidget(self.table)
        self.preview_node = None
        self._qc_preset_path = qc_preset_path
        self.clear()
        self.table.connect(self._selection_signal, self._preview)
        self.widget.connect("destroyed(QObject*)", self._remove_preview)

    def dispose(self):
        """Release PythonQt callbacks before Qt starts deleting the child table."""
        if self.widget is None:
            return
        self.table.disconnect(self._selection_signal, self._preview)
        self.widget.disconnect("destroyed(QObject*)", self._remove_preview)
        self.clear()
        self.widget.deleteLater()
        self.widget = None

    def _remove_preview(self, *_):
        node, self.preview_node = self.preview_node, None
        if node is not None and node.GetScene() is not None:
            node.GetScene().RemoveNode(node)

    def clear(self, reason="Chưa có trình tự khoan"):
        self._remove_preview()
        self.sequence = None
        self.sequence_qc = None
        self.sequence_qc_diagnostics = None
        self.sequence_qc_error = None
        self._opening = None
        self.table.setRowCount(0)
        self.status.setText(f"BLOCKED · {reason}")

    def refresh(self, plan, sleeve, kit, catalog_review, *, opening_direction_lps, qc_preset_path=None):
        import qt

        self.clear()
        try:
            sequence = build_drilling_sequence(plan, sleeve, kit, catalog_review)
            data = build_drill_protocol_table(sequence)
            self._opening = tuple(opening_direction_lps)
        except (GuideError, TypeError) as exc:
            self.clear(str(exc))
            return
        self.table.setColumnCount(len(data["headers"]))
        self.table.setHorizontalHeaderLabels(data["headers"])
        self.table.setRowCount(len(data["rows"]))
        for row, values in enumerate(data["rows"]):
            for col, value in enumerate(values):
                self.table.setItem(row, col, qt.QTableWidgetItem(value))
        self.table.resizeColumnsToContents()
        self.sequence = sequence
        eff_preset = qc_preset_path if qc_preset_path is not None else getattr(self, "_qc_preset_path", None)
        try:
            qc, diag, preset = evaluate_drilling_sequence_with_preset(sequence, preset_path=eff_preset)
        except (DrillSequenceQCStepError, DrillSequenceQCError, PhiF06GuardError, GuideError, TypeError, ValueError):
            self.sequence_qc = None
            self.sequence_qc_diagnostics = None
            self.sequence_qc_error = "QC_UNAVAILABLE"
            qc_line = format_drill_sequence_qc_status(None, None, None)
        else:
            self.sequence_qc = qc
            self.sequence_qc_diagnostics = diag
            self.sequence_qc_error = None
            qc_line = format_drill_sequence_qc_status(qc, diag, preset)
        self.status.setText(f'{data["title"]}\nChọn một bước để xem cữ 3D. Nguồn {data["source"]}\n{qc_line}')
        self.table.setCurrentCell(0, 0)

    def _preview(self, row, _col, previous, _previous_col):
        if self.sequence is None or row == previous:
            return
        self._remove_preview()
        if row < 0:
            return
        try:
            mesh = build_drill_stop_mesh(self.sequence, step_index=row + 1, opening_direction_lps=self._opening)
            self.preview_node = model_node_from_mesh_lps(
                mesh.vertices_lps, mesh.faces, name=f"ESTIMATED · Cữ khoan bước {row + 1} · RESEARCH ONLY",
                color_rgb=(1., .65, .1),
            )
            self.preview_node.SetSaveWithScene(False)
        except (GuideError, RuntimeError) as exc:
            self.clear(str(exc))
