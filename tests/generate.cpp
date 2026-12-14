#include "problem.hpp"
#include "tinympc/codegen.hpp"

int main(int argc, char **argv)
{
    TinySolver *solver = nullptr;
    if (argc != 2 || setup_problem(&solver))
        return 1;
    return tiny_codegen(solver, argv[1], 0);
}
