#-----------------------------------------------------------------------------
set(MODULE_NAME ImplantVN)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ImplantVN.py
  decision_panel.py
  logic/__init__.py
  logic/env_check.py
  logic/layers.py
  logic/mrml_bridge.py
  logic/reslice.py
  logic/shell_logic.py
  logic/workflow_gate.py
  ui/__init__.py
  ui/main_shell.py
  )

set(MODULE_PYTHON_RESOURCES
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

#-----------------------------------------------------------------------------
if(BUILD_TESTING)
  add_slicer_unittest(NAME ${MODULE_NAME}Tests)
endif()
