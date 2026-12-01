from __future__ import division

# The Boost extension is optional AT IMPORT TIME so that the pure-Python
# subpackages -- lunus.md (a self-contained MD engine) and lunus.sf (the
# differentiable structure-factor code, numpy+torch only) -- can be imported
# without a full cctbx module build. Neither uses lunus_ext. Before this,
# `import lunus.md.units` failed on a missing lunus_ext, even though
# __all__ below has always advertised md as the package's public submodule.
#
# Nothing is silently degraded: the extension's names are still bound
# normally when it loads, and when it does not, __getattr__ below turns any
# attempt to reach one into an ImportError naming the actual cause. Code that
# needs Process/LunusDIFFIMAGE therefore still fails loudly, just at first use
# rather than at import of an unrelated subpackage.
#
# THE EXTENSION IS LOADED ON FIRST USE, not at `import lunus`: the first time
# one of its names (_EXT_NAMES) or `lunus.ext` is looked up. Loading it means
# loading cctbx's Boost layer (boost_adaptbx), and where cctbx comes from the
# pip wheel (cctbx-base) that crashes the process if gemmi was imported first:
# the wheel carries its own libstdc++ (cctbx_base.libs/libstdc++-*.so), gemmi
# uses the system one, and libstdc++'s locale facet ids are process-wide
# unique symbols (STB_GNU_UNIQUE binds them across RTLD_LOCAL), so with the
# system copy loaded first, the wheel's first stream output
# (boost_python_meta_ext's platform_info) picks a wrong facet and segfaults.
# The other order, the wheel's copy first, works. Since every `import lunus.sf` imports lunus, a script
# that imported gemmi before lunus.sf crashed even though lunus.sf never uses
# the extension.
#
# Loading lazily alone would move the crash, not remove it: the eager load
# used to put the wheel's libstdc++ in first, so a script that imported lunus,
# then gemmi (or called a lunus.sf function that imports it), then cctbx,
# worked. So `import lunus` also makes the system libstdc++ GLOBAL
# (_libstdcxx_global). The wheel's copy then resolves the shared symbols to
# it, consistently, in either order -- the state torch's own import already
# leaves (its global-deps load makes libstdc++ global, transitively), which is why no
# process that imported torch first ever crashed, and the state the whole
# lunus.sf test suite, cctbx tests included, runs in. This changes no dlopen
# flags: later libraries still load locally (see _load_ext on why that
# matters). gemmi, then cctbx, with neither lunus nor torch imported first,
# still crashes; that is the wheel's, and lunus is not in it. The cost:
# `import lunus` pins the libstdc++.so.6 the loader finds (the env's, under
# conda or pixi) earlier than before, as `import torch` or `import gemmi`
# already does, so a later extension that needs a newer copy of the same
# soname, reached only through its own RPATH, would fail to load.


def _libstdcxx_global():
    """Make libstdc++.so.6 -- the copy already loaded, by soname, or else the
    one the loader finds -- global in this process. Linux only; elsewhere, or
    where there is no such library, nothing is done."""
    import sys
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        ctypes.CDLL("libstdc++.so.6", mode=ctypes.RTLD_GLOBAL)
    except (ImportError, OSError):     # no ctypes in this build, or no library
        pass


_libstdcxx_global()

_ext_import_error = None
_ext_loaded = False
import threading
_ext_lock = threading.RLock()
del threading

# Top-level names lunus_ext provides (lunus_ext.cpp, lunus_init_module).
# Only these, and `ext`, load it; everything else raises a plain
# AttributeError without touching cctbx.
#
# That distinction matters more than it looks. __getattr__ fires for EVERY
# missing attribute, including the optional ones that tooling probes for --
# pytest looks up `pytest_plugins` on any module it treats as a package, for
# instance. Raising ImportError for those turns a routine probe into a hard
# collection error, which is exactly what happened before this list existed;
# loading the extension for them would bring back the gemmi crash above.
_EXT_NAMES = frozenset(["Process", "LunusDIFFIMAGE", "LunusLAT3D",
                        "foo2", "kokkos_start", "kokkos_stop"])


def _load_ext():
    """Import lunus_ext once, binding its names here as `from lunus_ext
    import *` did; on failure, keep the ImportError for __getattr__.

    THE DLOPEN FLAGS ARE RESTORED HERE, not left to boost_adaptbx. Its
    import_ext sets RTLD_GLOBAL for the extension's load and restores the
    previous flags only when the import SUCCEEDS; an ImportError leaves the
    whole process loading every later shared library with RTLD_GLOBAL. Where
    cctbx is installed but lunus_ext is not built -- the pixi environment, or
    a pip install alongside a conda cctbx, which is where lunus.sf runs --
    that is every load attempt. (Without cctbx at all, `import boost_adaptbx`
    fails before the flags are touched.) torch.compile then breaks, silently
    first: each inductor CPU kernel library exports a function named `kernel`
    and calls it through the PLT, so with global symbol binding EVERY kernel
    library loaded after the first calls the first one's `kernel`, whatever
    function or shape it was compiled for. A second compiled function gives
    wrong numbers with no error at all; compute_density, which compiles two
    cores and recompiles the scatter for new chunk shapes, produced wrong
    densities and then segfaulted (test_torch_pipeline.py, 2026-11-15).

    The lock keeps a second thread from seeing a half-finished load (and
    from saving RTLD_GLOBAL as the flags to restore). Any failure other than
    ImportError propagates and leaves the load to be retried, so it is raised
    again at the next use rather than turning into a bare AttributeError.
    """
    global _ext_loaded, _ext_import_error
    with _ext_lock:
        if _ext_loaded:
            return
        import sys
        flags = sys.getdlopenflags() if hasattr(sys, "getdlopenflags") else None
        try:
            import boost_adaptbx.boost.python as bp
            ext = bp.import_ext("lunus_ext")
        except ImportError as e:
            ext = None
            _ext_import_error = e
        finally:
            if flags is not None:
                sys.setdlopenflags(flags)
        namespace = globals()
        namespace["ext"] = ext
        if ext is not None:
            namespace.update((k, getattr(ext, k)) for k in dir(ext)
                             if not k.startswith("_"))
        _ext_loaded = True


__all__ = ["md"]


def __getattr__(name):
    """Load the extension on first use of one of its names, and report its
    absence at the point of use (PEP 562).

    Only reached for names this module does not define, so it costs nothing
    once lunus_ext has loaded.
    """
    if name == "ext" or name in _EXT_NAMES or name.startswith("Lunus"):
        _load_ext()
        namespace = globals()
        if name in namespace:
            return namespace[name]
        if _ext_import_error is not None:
            raise ImportError(
                "lunus.%s requires the lunus_ext Boost extension, which is "
                "not importable: %s\n"
                "Build lunus as a cctbx module (place the repo in a cctbx "
                "modules/ directory, then `libtbx.configure lunus; make`). "
                "The pure-Python subpackages lunus.md and lunus.sf do not "
                "need it." % (name, _ext_import_error)
            )
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
