add_executable(generate_test_problem generate.cpp)
target_link_libraries(generate_test_problem PRIVATE tinympcstatic)

set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(
    OUTPUT "${generated}/src/tiny_data.cpp" "${generated}/tinympc/tiny_data.hpp"
           "${generated}/src/tiny_main.cpp"
    COMMAND generate_test_problem "${generated}"
    DEPENDS generate_test_problem
    VERBATIM
)
add_executable(test_codegen test_codegen.cpp "${generated}/src/tiny_data.cpp")
target_include_directories(test_codegen PRIVATE "${generated}" "${PROJECT_SOURCE_DIR}/src/tinympc")
target_link_libraries(test_codegen PRIVATE tinympcstatic)
add_test(NAME codegen_round_trip COMMAND test_codegen)

add_executable(test_adaptive_rho test_adaptive_rho.cpp)
target_link_libraries(test_adaptive_rho PRIVATE tinympcstatic)
add_test(NAME adaptive_rho COMMAND test_adaptive_rho)
