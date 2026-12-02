# Fails the configuration if VTK was built with the other libstdc++ std::string ABI than this
# build (_GLIBCXX_USE_CXX11_ABI). VTK >= 9.4 objects hold a std::string, so a mismatch does not
# show up as a link error in our code but as crashes inside VTK. The pip `vtk` wheels for Linux
# (and their wheel SDKs) use the old ABI (0): building against them needs
# -D_GLIBCXX_USE_CXX11_ABI=0 for spacetime and every C++ dependency (GTSAM, jsoncpp), e.g. through
# CXXFLAGS. Only libstdc++ has two ABIs, and only VTK >= 9.4 has vtkObject::SetObjectName.
set(SPACETIME_CHECK_VTK_STRING_ABI_SOURCE ${CMAKE_CURRENT_LIST_DIR}/CheckVTKStringABI.cxx)
function(spacetime_check_vtk_string_abi)
    if(MSVC OR APPLE OR VTK_VERSION VERSION_LESS 9.4)
        return()
    endif()
    try_compile(SPACETIME_VTK_STRING_ABI_MATCHES ${CMAKE_BINARY_DIR}/CheckVTKStringABI
        SOURCES ${SPACETIME_CHECK_VTK_STRING_ABI_SOURCE}
        LINK_LIBRARIES VTK::CommonCore
        CXX_STANDARD 20
        OUTPUT_VARIABLE output)
    if(NOT SPACETIME_VTK_STRING_ABI_MATCHES)
        message(FATAL_ERROR
            "VTK ${VTK_VERSION} (${VTK_DIR}) does not link with this build's std::string ABI: it was most likely "
            "built with the other value of _GLIBCXX_USE_CXX11_ABI. The pip vtk wheel's SDK on Linux uses the old ABI: "
            "build spacetime and its C++ dependencies (GTSAM, jsoncpp) with -D_GLIBCXX_USE_CXX11_ABI=0 (e.g. "
            "CXXFLAGS=-D_GLIBCXX_USE_CXX11_ABI=0), or use a VTK built with the default ABI.\n${output}")
    endif()
endfunction()
