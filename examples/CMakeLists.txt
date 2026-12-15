# Basic examples
add_executable(quadrotor_tracking quadrotor_tracking.cpp)
target_link_libraries(quadrotor_tracking LINK_PUBLIC tinympcstatic)

add_executable(quadrotor_hovering quadrotor_hovering.cpp)
target_link_libraries(quadrotor_hovering LINK_PUBLIC tinympcstatic)

add_executable(cartpole_example cartpole_example.cpp)
target_link_libraries(cartpole_example LINK_PUBLIC tinympcstatic)

# Linear constraint example
add_executable(quadrotor_linear_constraints quadrotor_linear_constraints.cpp)
target_link_libraries(quadrotor_linear_constraints LINK_PUBLIC tinympcstatic)

# Time-varying Linear constraint example
add_executable(quadrotor_tv_linear_constraints quadrotor_tv_linear_constraints.cpp)
target_link_libraries(quadrotor_tv_linear_constraints LINK_PUBLIC tinympcstatic)

# Conic example
add_executable(rocket_landing_mpc rocket_landing_mpc.cpp)
target_link_libraries(rocket_landing_mpc LINK_PUBLIC tinympcstatic)

# Codegen examples
add_executable(codegen_random codegen_random.cpp)
target_link_libraries(codegen_random LINK_PUBLIC tinympcstatic)
if(MINGW)
    target_link_libraries(codegen_random LINK_PUBLIC "stdc++fs")
endif(MINGW)

add_executable(codegen_cartpole codegen_cartpole.cpp)
target_link_libraries(codegen_cartpole LINK_PUBLIC tinympcstatic)
if(MINGW)
    target_link_libraries(codegen_cartpole LINK_PUBLIC "stdc++fs")
endif(MINGW)

# Build the generated sources against the same library and headers as the examples.
# Running a generator requires a native build. Only run it on explicit request.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT CMAKE_CROSSCOMPILING)
    foreach(model IN ITEMS cartpole random)
        set(generated "${PROJECT_BINARY_DIR}/tinympc_generated_code_${model}_example")
        set(sources "${generated}/src/tiny_data.cpp" "${generated}/src/tiny_main.cpp")
        add_custom_command(
            OUTPUT ${sources} "${generated}/tinympc/tiny_data.hpp"
            COMMAND codegen_${model}
            WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
            DEPENDS codegen_${model}
            VERBATIM
        )
        add_executable(generated_${model} EXCLUDE_FROM_ALL ${sources})
        target_include_directories(generated_${model} PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}/src/tinympc")
        target_link_libraries(generated_${model} PRIVATE tinympcstatic)
    endforeach()
endif()

# Adaptive rho benchmark
add_executable(quadrotor_adaptive_rho quadrotor_adaptive_rho.cpp)
target_link_libraries(quadrotor_adaptive_rho LINK_PUBLIC tinympcstatic)
