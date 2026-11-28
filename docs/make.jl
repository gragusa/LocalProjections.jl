using Documenter
using LocalProjections

makedocs(
    sitename = "LocalProjections.jl",
    modules = [LocalProjections],
    checkdocs = :exports,  # Only check exported functions
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true"
    ),
    pages = [
        "Home" => "index.md",
        "Tutorials" => [
            "Getting Started" => "tutorials/basic.md",
            "Transformations" => "tutorials/transformations.md",
            "Inference" => "tutorials/inference.md",
            "Plotting" => "tutorials/plotting.md",
        ],
        "API Reference" => "api.md",
    ]
)

# Uncomment for GitHub Pages deployment
# deploydocs(
#     repo = "github.com/YOUR_USERNAME/LocalProjections.jl.git",
#     devbranch = "main",
# )
