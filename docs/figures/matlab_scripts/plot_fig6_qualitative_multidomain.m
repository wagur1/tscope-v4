function fig = plot_fig6_qualitative_multidomain(repoRoot, outDir)
% PLOT_FIG6_QUALITATIVE_MULTIDOMAIN  Render T-SCOPE v4 Fig. 6 (4x5 Multi-Domain Grid).
%   Base MATLAB (R2020b-R2026a), zero toolboxes required (uses image + axis image).
%
%   fig = plot_fig6_qualitative_multidomain(repoRoot, outDir)
%   Reads the 20 lossless RGB tiles from docs/figures/qualitative_tiles
%   (falling back to fullfile(outDir, 'qualitative_tiles')) and rate metadata
%   from qualitative_v4_summary.json, then exports a 300-DPI PNG in unified
%   MATLAB HG2 style (PNG-only).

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

tileDir = fullfile(figDir, "qualitative_tiles");
if ~isfolder(tileDir)
    tileDir = fullfile(outDir, "qualitative_tiles");
end
jsonPath = fullfile(repoRoot, "outputs_v4_multidomain", ...
    "qualitative_demos", "qualitative_v4_summary.json");

if ~isfolder(tileDir)
    error("plot_fig6_qualitative_multidomain:MissingTiles", ...
        "Tile directory not found: %s", tileDir);
end
if ~isfile(jsonPath)
    error("plot_fig6_qualitative_multidomain:MissingSummary", ...
        "Summary JSON not found: %s", jsonPath);
end
if ~isfolder(outDir)
    mkdir(outDir);
end

summary = jsondecode(fileread(jsonPath));

% Row specification: {jsonKey, rowLine1, rowLine2Fmt, rawAncCount, rawFullCount}
% Note: qualitative_v4_summary.json stores GT-matched TP counts (9/8, 5/5, 11/11, 2/2);
% the raw overlay counts drawn directly inside the extracted tiles are (9/9, 5/5, 11/11, 10/9).
rowSpecs = { ...
    'mot17',      'MOT17 (Ped Det)',        'MOT17-13-FRCNN (t=%d)',  9,  9; ...
    'kitti_mots', 'KITTI-MOTS (InstSeg)',   'KITTI-0002 (t=%d)',      5,  5; ...
    'visdrone',   'VisDrone (ZS YOLOv8s)',  'uav0000182 (t=%d)',     11, 11; ...
    'davis',      'DAVIS-2017 (Video Seg)', 'car-roundabout (t=%d)', 10,  9};
nRows = size(rowSpecs, 1);
nCols = 5;

colTitles = { ...
    'Clean Input', ...
    'Pre-Edited {\it I}_{edit,t} (Full)', ...
    '16{\times}16 QG {\Delta}QP Guard', ...
    'HEVC/H.265 Anchor (x265, CRF=37)', ...
    'T-SCOPE Full (CRF=37)'};

inkColor  = [0.149 0.149 0.149];  % #262626
fullBlue  = [0.000 0.447 0.741];  % #0072BD (MATLAB lines(1))
fontName  = 'Arial';

fig = figure('Color', 'white', 'Units', 'inches', ...
    'Position', [0.5, 0.5, 16.4, 9.8], 'Visible', 'off');
tl = tiledlayout(fig, nRows, nCols, ...
    'TileSpacing', 'compact', 'Padding', 'compact');

for r = 1:nRows
    dKey     = rowSpecs{r, 1};
    rowLine1 = rowSpecs{r, 2};
    rowLine2 = sprintf(rowSpecs{r, 3}, summary.(dKey).t_show);
    ancCnt   = rowSpecs{r, 4};
    fullCnt  = rowSpecs{r, 5};

    info     = summary.(dKey);
    ancBpp   = info.anchor_total_bpp;
    fullBpp  = info.tscope_full_total_bpp;
    fullSav  = info.tscope_full_rate_delta_pct;
    detName  = info.detector;

    for c = 1:nCols
        tilePath = fullfile(tileDir, sprintf('tile_r%d_c%d.png', r, c));
        if ~isfile(tilePath)
            error('plot_fig6_qualitative_multidomain:MissingTile', ...
                'Missing tile image: %s', tilePath);
        end
        img = imread(tilePath);

        ax = nexttile(tl, (r - 1) * nCols + c);
        image(ax, img);
        axis(ax, 'image');
        set(ax, ...
            'XTick', [], 'YTick', [], ...
            'Box', 'on', ...
            'XColor', inkColor, 'YColor', inkColor, ...
            'LineWidth', 0.75, ...
            'Layer', 'top', ...
            'FontName', fontName);

        if r == 1
            title(ax, colTitles{c}, ...
                'Interpreter', 'tex', ...
                'FontName', fontName, 'FontSize', 10.0, ...
                'FontWeight', 'bold', 'Color', inkColor);
        end

        if c == 1
            ylabel(ax, {rowLine1; rowLine2}, ...
                'Interpreter', 'none', ...
                'FontName', fontName, 'FontSize', 8.8, ...
                'FontWeight', 'bold', 'Color', inkColor);
        end

        if c == 4
            xlabel(ax, sprintf('%.4f bpp | %s=%d', ancBpp, detName, ancCnt), ...
                'Interpreter', 'none', ...
                'FontName', fontName, 'FontSize', 8.5, ...
                'Color', inkColor);
        elseif c == 5
            xlabel(ax, sprintf('%.4f bpp (%+.1f%%) | %s=%d', ...
                fullBpp, fullSav, detName, fullCnt), ...
                'Interpreter', 'none', ...
                'FontName', fontName, 'FontSize', 8.5, ...
                'FontWeight', 'bold', 'Color', fullBlue);
        end
    end
end

pngPath = fullfile(outDir, 'fig_v4_qualitative_multidomain.png');
exportgraphics(fig, pngPath, 'Resolution', 300, 'BackgroundColor', 'white');
if nargout == 0
    close(fig);
end
fprintf('Saved %s\n', pngPath);
end
