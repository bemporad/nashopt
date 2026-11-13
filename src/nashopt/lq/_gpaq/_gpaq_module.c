/*
 * _gpaq_module.c
 *
 * Minimal Python extension-module stub, compiled together with gnep_pqp.c
 * into nashopt/lq/_gpaq_lib.<ext-suffix> by setup.py. The module itself
 * exposes nothing: nashopt/lq/gpaq.py loads the same shared object via
 * ctypes and calls gnep_pqp_solve() directly. The stub only exists so that
 * setuptools can build and install the C solver as a regular extension.
 *
 * (C) 2026 A. Bemporad
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

static struct PyModuleDef gpaq_lib_module = {
    PyModuleDef_HEAD_INIT,
    "_gpaq_lib",
    "Compiled gPAQ solver (gnep_pqp.c), loaded via ctypes by nashopt.lq.gpaq.",
    -1,
    NULL
};

PyMODINIT_FUNC PyInit__gpaq_lib(void)
{
    return PyModule_Create(&gpaq_lib_module);
}
