/*******************************************************************************
* Copyright 2026 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#ifndef GPU_INTEL_GEMMSTONE_ERRORS_HPP
#define GPU_INTEL_GEMMSTONE_ERRORS_HPP

#include <exception>

#include "common/c_types_map.hpp"
#include "common/verbose.hpp"
#include "internal/utils.hpp"
#include "ngen_register_allocator.hpp"

// Attach to a try block in a status-returning function or lambda.
#define GEMMSTONE_CATCH_REJECT(apitype, component, operation, reject) \
    catch (const gemmstone::unexpected_exception &e) { \
        VERROR(apitype, component, "%s failed: %s", operation, e.what()); \
        return status::runtime_error; \
    } \
    catch (const gemmstone::gemmstone_error &e) { \
        return (reject)(e.what()); \
    } \
    catch (const ngen::out_of_registers_exception &e) { \
        return (reject)(e.what()); \
    } \
    catch (const std::exception &e) { \
        VERROR(apitype, component, "%s failed: %s", operation, e.what()); \
        return status::runtime_error; \
    }

#define GEMMSTONE_CATCH(apitype, component, operation) \
    GEMMSTONE_CATCH_REJECT( \
            apitype, component, operation, [&](const char *why) { \
        VDEBUGINFO(4, apitype, component, "%s rejected: %s", operation, why); \
        return status::unimplemented; \
    })

#endif
