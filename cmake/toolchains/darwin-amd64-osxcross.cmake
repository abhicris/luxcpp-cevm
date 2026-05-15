# cmake toolchain — cross-compile from Linux to darwin/amd64 via osxcross.
#
# Expected env vars (set by .github/scripts/install-osxcross.sh):
#   OSXCROSS_ROOT      — install prefix containing target/bin and target/SDK
#   OSXCROSS_TARGET    — e.g. x86_64-apple-darwin22 (matches SDK version)
#   OSXCROSS_SDK       — absolute path to the .sdk directory inside SDK/
#
# Deployment target: 10.13 (High Sierra) — broadest compat for amd64 Macs.
# Bumping requires a coordinated release notes change.

set(CMAKE_SYSTEM_NAME Darwin)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

set(CMAKE_OSX_ARCHITECTURES x86_64)
set(CMAKE_OSX_DEPLOYMENT_TARGET "10.13")

if(NOT DEFINED ENV{OSXCROSS_ROOT})
  message(FATAL_ERROR "OSXCROSS_ROOT not set; source osxcrossenv first.")
endif()
if(NOT DEFINED ENV{OSXCROSS_TARGET})
  message(FATAL_ERROR "OSXCROSS_TARGET not set; source osxcrossenv first.")
endif()
if(NOT DEFINED ENV{OSXCROSS_SDK})
  message(FATAL_ERROR "OSXCROSS_SDK not set; source osxcrossenv first.")
endif()

set(OSXCROSS_ROOT $ENV{OSXCROSS_ROOT})
set(OSXCROSS_TARGET $ENV{OSXCROSS_TARGET})
set(CMAKE_OSX_SYSROOT $ENV{OSXCROSS_SDK})

set(CMAKE_C_COMPILER   "${OSXCROSS_ROOT}/target/bin/${OSXCROSS_TARGET}-clang")
set(CMAKE_CXX_COMPILER "${OSXCROSS_ROOT}/target/bin/${OSXCROSS_TARGET}-clang++")
set(CMAKE_AR           "${OSXCROSS_ROOT}/target/bin/${OSXCROSS_TARGET}-ar"     CACHE FILEPATH "")
set(CMAKE_RANLIB       "${OSXCROSS_ROOT}/target/bin/${OSXCROSS_TARGET}-ranlib" CACHE FILEPATH "")
set(CMAKE_STRIP        "${OSXCROSS_ROOT}/target/bin/${OSXCROSS_TARGET}-strip"  CACHE FILEPATH "")
set(CMAKE_INSTALL_NAME_TOOL "${OSXCROSS_ROOT}/target/bin/${OSXCROSS_TARGET}-install_name_tool" CACHE FILEPATH "")

# Search target sysroot ONLY for libs/headers; tools come from host.
set(CMAKE_FIND_ROOT_PATH ${CMAKE_OSX_SYSROOT})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
