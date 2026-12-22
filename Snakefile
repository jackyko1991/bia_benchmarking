"""
BIA benchmark — Snakemake is only used to regenerate figures.

Benchmarks are run with the multi-platform runner (see README.md):

    pixi run bench list
    pixi run bench run <platform> --suite smoke|single|scale [--yes]
    pixi run bench fetch <platform>

Plot everything under results/ into figures/ (local, no hardware-specific inputs):

    pixi run snakemake plot -j 1        # or simply: pixi run plot
"""

configfile: "config/benchmark_config.yaml"


rule plot:
    localrule: True
    shell:
        "python analysis/plot_results.py"
