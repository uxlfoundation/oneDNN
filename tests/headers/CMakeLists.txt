#===============================================================================
# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#===============================================================================

# The library is built as C++20, but the C++ API headers support older
# standards. Each header is compiled on its own to catch missing includes too.

set(headers
    dnnl.hpp
    dnnl_common.hpp
    dnnl_graph.hpp
    dnnl_threadpool.hpp
    dnnl_threadpool_iface.hpp
    dnnl_ukernel.hpp)
if(DNNL_GPU_RUNTIME STREQUAL "OCL")
    list(APPEND headers dnnl_ocl.hpp dnnl_graph_ocl.hpp)
endif()
if(DNNL_GPU_RUNTIME STREQUAL "ZE")
    list(APPEND headers dnnl_ze.hpp)
endif()
if(DNNL_WITH_SYCL)
    list(APPEND headers dnnl_sycl.hpp dnnl_graph_sycl.hpp)
endif()

# Test the oldest standard the headers support. The library itself compiles
# them as C++20, which covers the newest one.
# MSVC doesn't support standards older than C++14.
if(MSVC)
    set(std 14)
else()
    set(std 11)
endif()
# SYCL requires C++17, and SYCL builds pass `-fsycl` to every source.
if(DNNL_WITH_SYCL)
    set(std 17)
endif()

set(srcs)
foreach(header ${headers})
    get_filename_component(name ${header} NAME_WE)
    set(src ${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp)
    configure_file(header.cpp.in ${src} @ONLY)
    list(APPEND srcs ${src})
endforeach()

set(target test_api_headers_cxx${std})
add_library(${target} OBJECT ${srcs})
set_target_properties(${target} PROPERTIES
    CXX_STANDARD ${std}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)
