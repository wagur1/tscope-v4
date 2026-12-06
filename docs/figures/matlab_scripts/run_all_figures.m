function run_all_figures(repoRoot, outDir)
% RUN_ALL_FIGURES  Master MATLAB runner for all 6 T-SCOPE v4 data & visual figures.
%   Base MATLAB (R2020b-R2026a), zero toolboxes required.
%
%   Usage (from matlab_scripts folder or with matlab_scripts on MATLAB path):
%       run_all_figures()
%       run_all_figures("<repo-root>", "<repo-root>/docs/figures")
%
%   Generates publication-ready 300-DPI PNG outputs (PNG-only) for:
%     Fig. 1: fig_v4_multidomain_comparison.png
%     Fig. 2: fig_v4_rd_curves_multidomain.png
%     Fig. 3: fig_v4_crosscodec_rd_curves.png
%     Fig. 4: fig_v4_detectors_and_ablation.png
%     Fig. 5: fig_v4_fg_bg_quality.png
%     Fig. 6: fig_v4_qualitative_multidomain.png

arguments
    repoRoot (1,1) string = ""
    outDir   (1,1) string = ""
end

scriptsDir = fileparts(mfilename('fullpath'));
figDir     = fileparts(scriptsDir);
if strlength(repoRoot) == 0
    repoRoot = string(fileparts(fileparts(figDir)));
end
if strlength(outDir) == 0
    outDir = string(figDir);
end

if ~isfolder(repoRoot)
    error("run_all_figures:MissingRepo", ...
        "Repository root not found: %s", repoRoot);
end
if ~isfolder(outDir)
    mkdir(outDir);
end

tStart = tic;
fprintf('=================================================================\n');
fprintf('T-SCOPE v4 Master MATLAB Figure Runner\n');
fprintf('  repoRoot : %s\n', repoRoot);
fprintf('  outDir   : %s\n', outDir);
fprintf('=================================================================\n');

fprintf('[1/6] Running plot_fig1_multidomain_comparison...\n');
plot_fig1_multidomain_comparison(repoRoot, outDir);

fprintf('[2/6] Running plot_fig2_rd_curves_multidomain...\n');
plot_fig2_rd_curves_multidomain(repoRoot, outDir);

fprintf('[3/6] Running plot_fig3_crosscodec_rd_curves...\n');
plot_fig3_crosscodec_rd_curves(repoRoot, outDir);

fprintf('[4/6] Running plot_fig4_detectors_and_ablation...\n');
plot_fig4_detectors_and_ablation(repoRoot, outDir);

fprintf('[5/6] Running plot_fig5_fg_bg_quality...\n');
plot_fig5_fg_bg_quality(repoRoot, outDir);

fprintf('[6/6] Running plot_fig6_qualitative_multidomain...\n');
plot_fig6_qualitative_multidomain(repoRoot, outDir);

fprintf('=================================================================\n');
fprintf('Completed all 6 T-SCOPE v4 MATLAB figures (300-DPI PNG-only) in %.2f s.\n', toc(tStart));
fprintf('=================================================================\n');
end
