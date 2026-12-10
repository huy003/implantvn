#-----------------------------------------------------------------------------
set(MODULE_NAME ImplantVN)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ImplantVN.py
  ImplantVNLib/__init__.py
  ImplantVNLib/decision_panel.py
  ImplantVNLib/logic/__init__.py
  ImplantVNLib/logic/env_check.py
  ImplantVNLib/logic/layers.py
  ImplantVNLib/logic/mrml_bridge.py
  ImplantVNLib/logic/reslice.py
  ImplantVNLib/logic/shell_logic.py
  ImplantVNLib/logic/workflow_gate.py
  ImplantVNLib/ui/__init__.py
  ImplantVNLib/ui/main_shell.py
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
