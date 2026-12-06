function fig = plot_fig5_fg_bg_quality(repoRoot, outDir)
% PLOT_FIG5_FG_BG_QUALITY  Render T-SCOPE v4 Fig. 5 (FG ROI vs. BG Quality).
%   Base MATLAB (R2020b-R2026a), zero toolboxes required.
%
%   fig = plot_fig5_fg_bg_quality(repoRoot, outDir)
%   Reads eval_fg_bg_quality.json at CRF 37 (HEVC/H.265 libx265 LDP, GOP=32) and
%   exports a publication-ready 300-DPI PNG in MATLAB HG2 style (PNG-only).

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

jsonPath = fullfile(repoRoot, "outputs_v4_multidomain", "eval_reports", ...
    "eval_fg_bg_quality.json");
if ~isfile(jsonPath)
    error("plot_fig5_fg_bg_quality:MissingData", ...
        "Input JSON not found: %s", jsonPath);
end
if ~isfolder(outDir)
    mkdir(outDir);
end

fgRep = jsondecode(fileread(jsonPath));
domainsStruct = fgRep.domains;

% Domain specification: {json_key, line1, line2}
domainSpecs = { ...
    'kitti_mots', 'KITTI-MOTS', '(-62.2% MR50)'; ...
    'mot17',      'MOT17',      '(-31.8% FR50)'; ...
    'visdrone',   'VisDrone',   '(-42.9% FR50)'; ...
    'davis',      'DAVIS-2017', '(-30.1% J&F)'};
nDom = size(domainSpecs, 1);

% Unified MATLAB HG2 lines(7) color spec: {key, label, fgRGB, bgRGB}
methodSpecs = { ...
    'anchor',                   'HEVC/H.265 Anchor', [0.302 0.302 0.302], [0.741 0.741 0.741]; ...
    'official_miccunifi_scope', 'Official SCOPE',    [0.929 0.694 0.125], [0.969 0.875 0.612]; ...
    'v4_resnet18_iwa',          'T-SCOPE IWA',       [0.851 0.325 0.098], [0.941 0.698 0.588]; ...
    'v4_resnet18_full',         'T-SCOPE Full',      [0.000 0.447 0.741], [0.600 0.780 0.902]};
nMet = size(methodSpecs, 1);

% Extract CRF 37 metrics
fgPsnr = zeros(nDom, nMet);
bgPsnr = zeros(nDom, nMet);
fgSsim = zeros(nDom, nMet);
bgSsim = zeros(nDom, nMet);
fgArea = zeros(nDom, 1);
dPsnrFull = zeros(nDom, 1);
dSsimFull = zeros(nDom, 1);

for d = 1:nDom
    dKey = domainSpecs{d, 1};
    mStruct = domainsStruct.(dKey).methods;
    qAnc = getQpEntry(mStruct.anchor.per_qp, '37');
    fgArea(d) = qAnc.fg_area_pct;
    for m = 1:nMet
        mKey = methodSpecs{m, 1};
        qEntry = getQpEntry(mStruct.(mKey).per_qp, '37');
        fgPsnr(d, m) = qEntry.fg_psnr_db;
        bgPsnr(d, m) = qEntry.bg_psnr_db;
        fgSsim(d, m) = qEntry.fg_msssim;
        bgSsim(d, m) = qEntry.bg_msssim;
        if strcmp(mKey, 'v4_resnet18_full')
            dPsnrFull(d) = qEntry.psnr_fg_minus_bg_db;
            dSsimFull(d) = qEntry.msssim_fg_minus_bg;
        end
    end
end

% Multi-line TeX x-tick labels
xLabels = cell(1, nDom);
for d = 1:nDom
    xLabels{d} = sprintf('%s\\newline%s\\newlineFG Area %.1f%%', ...
        domainSpecs{d, 2}, domainSpecs{d, 3}, fgArea(d));
end

% Visual constants (MATLAB HG2 standard)
inkColor  = [0.149 0.149 0.149];  % #262626
fullBlue  = [0.000 0.447 0.741];  % #0072BD
darkBlue  = [0.000 0.310 0.545];  % #004F8B
fontName  = 'Arial';

fig = figure('Color', 'white', 'Units', 'inches', ...
    'Position', [1, 1, 14.2, 5.2], 'Visible', 'off');
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

xIdx = 1:nDom;
grpW = 0.80;
metW = grpW / nMet;
barW = metW * 0.43;
pairShift = barW * 0.54;

panelCfg = { ...
    fgPsnr, bgPsnr, dPsnrFull, ...
    '(a) Foreground ROI vs. Background PSNR at CRF 37 (dB)', ...
    'PSNR (dB; solid = FG, hatched = BG)', ...
    [19.5, 30.2], 20:2:30, true; ...
    fgSsim, bgSsim, dSsimFull, ...
    '(b) Foreground ROI vs. Background 5-Scale MS-SSIM at CRF 37', ...
    '5-Scale MS-SSIM (solid = FG, hatched = BG)', ...
    [0.76, 0.985], 0.775:0.025:0.975, false};

fgHandles = gobjects(1, nMet);
bgHandles = gobjects(1, nMet);
ax1 = gobjects(1, 1);

for p = 1:2
    ax = nexttile(tl, p);
    if p == 1
        ax1 = ax;
    end
    hold(ax, 'on');

    fgData  = panelCfg{p, 1};
    bgData  = panelCfg{p, 2};
    dFull   = panelCfg{p, 3};
    pTitle  = panelCfg{p, 4};
    yLbl    = panelCfg{p, 5};
    yLim    = panelCfg{p, 6};
    yTicks  = panelCfg{p, 7};
    isPsnr  = panelCfg{p, 8};

    for m = 1:nMet
        offCenter = (m - (nMet + 1) / 2.0) * metW;
        xFg = xIdx + offCenter - pairShift;
        xBg = xIdx + offCenter + pairShift;

        bFg = bar(ax, xFg, fgData(:, m), barW, ...
            'FaceColor', methodSpecs{m, 3}, ...
            'EdgeColor', inkColor, 'LineWidth', 0.6, ...
            'BaseValue', yLim(1));
        bBg = bar(ax, xBg, bgData(:, m), barW, ...
            'FaceColor', methodSpecs{m, 4}, ...
            'EdgeColor', inkColor, 'LineWidth', 0.6, ...
            'BaseValue', yLim(1));

        % Diagonal hatch overlay on BG bars using pure Base MATLAB line()
        for d = 1:nDom
            addBarHatch(ax, xBg(d), barW, yLim(1), bgData(d, m), yLim, inkColor);
        end

        if p == 1
            fgHandles(m) = bFg;
            bgHandles(m) = bBg;
        end
    end

    % Non-overlapping Delta(FG-BG) callouts above T-SCOPE Full pair (m = 4)
    offFull = (nMet - (nMet + 1) / 2.0) * metW;
    xFullCenter = xIdx + offFull;
    for d = 1:nDom
        topPair = max(fgData(d, nMet), bgData(d, nMet));
        neighborBg = bgData(d, nMet - 1); % T-SCOPE IWA BG adjacent to Full FG
        if isPsnr
            yClear = max(topPair, neighborBg) + 0.36;
            txtStr = sprintf('\\Delta%+.1f dB', dFull(d));
            stemGap = 0.14;
        else
            yClear = max(topPair, neighborBg) + 0.008;
            txtStr = sprintf('\\Delta%+.2f', dFull(d));
            stemGap = 0.003;
        end
        if (yClear - topPair) > (stemGap * 3.5)
            plot(ax, [xFullCenter(d), xFullCenter(d)], ...
                [topPair + stemGap * 0.5, yClear - stemGap * 0.6], ...
                '-', 'Color', fullBlue, 'LineWidth', 0.75);
        end
        text(ax, xFullCenter(d), yClear, txtStr, ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
            'FontName', fontName, 'FontSize', 8.0, 'FontWeight', 'bold', ...
            'Color', darkBlue, 'Interpreter', 'tex');
    end

    % Authentic MATLAB HG2 axes styling
    set(ax, ...
        'Box', 'on', ...
        'Color', 'white', ...
        'XColor', inkColor, 'YColor', inkColor, ...
        'LineWidth', 0.85, ...
        'TickDir', 'in', 'TickLength', [0.012 0.012], ...
        'FontName', fontName, 'FontSize', 9.0, ...
        'XLim', [0.45, nDom + 0.55], ...
        'XTick', xIdx, 'XTickLabel', xLabels, ...
        'TickLabelInterpreter', 'tex', ...
        'YLim', yLim, 'YTick', yTicks, ...
        'YGrid', 'on', 'XGrid', 'off', ...
        'GridColor', inkColor, 'GridAlpha', 0.15, 'GridLineStyle', '-', ...
        'Layer', 'top');
    if ~isPsnr
        ytickformat(ax, '%.3f');
    end

    ylabel(ax, yLbl, 'FontName', fontName, 'FontSize', 10.0, ...
        'FontWeight', 'bold', 'Color', inkColor);
    title(ax, pTitle, 'FontName', fontName, 'FontSize', 10.5, ...
        'FontWeight', 'bold', 'Color', inkColor);
    hold(ax, 'off');
end

% Shared square-cornered MATLAB HG2 legend (2 rows x 4 cols: FG top, BG bottom)
legHandles = [fgHandles, bgHandles];
legLabels  = cell(1, 2 * nMet);
for m = 1:nMet
    legLabels{m}        = sprintf('%s (FG)', methodSpecs{m, 2});
    legLabels{nMet + m} = sprintf('%s (BG)', methodSpecs{m, 2});
end
lgd = legend(ax1, legHandles, legLabels, ...
    'NumColumns', 4, 'Orientation', 'horizontal', ...
    'FontName', fontName, 'FontSize', 8.8, ...
    'Color', 'white', 'EdgeColor', inkColor, 'LineWidth', 0.75);
lgd.Layout.Tile = 'north';

title(tl, ...
    'Transparent Semantic Rate Redistribution: Foreground Preserved vs. Background Compressed (HEVC/H.265 libx265 LDP, CRF 37)', ...
    'FontName', fontName, 'FontSize', 11.2, 'FontWeight', 'bold', 'Color', inkColor);

pngPath = fullfile(outDir, 'fig_v4_fg_bg_quality.png');
exportgraphics(fig, pngPath, 'Resolution', 300, 'BackgroundColor', 'white');
if nargout == 0
    close(fig);
end
fprintf('Saved %s\n', pngPath);
end


function qStruct = getQpEntry(perQp, qpStr)
% GETQPENTRY  Retrieve numeric-keyed JSON sub-struct decoded by jsondecode.
xName = ['x', qpStr];
if isfield(perQp, xName)
    qStruct = perQp.(xName);
    return;
end
fNames = fieldnames(perQp);
for k = 1:numel(fNames)
    if endsWith(fNames{k}, qpStr)
        qStruct = perQp.(fNames{k});
        return;
    end
end
error('plot_fig5_fg_bg_quality:MissingQP', 'QP entry %s not found.', qpStr);
end


function addBarHatch(ax, xCenter, barW, yBottom, yTop, yLim, hatchCol)
% ADDBARHATCH  Draw crisp 45-degree visual hatch lines in pure Base MATLAB.
if yTop <= yBottom
    return;
end
xL = xCenter - barW * 0.5;
xR = xCenter + barW * 0.5;
ySpan = yLim(2) - yLim(1);
xSpan = 4.1; % approximate axes XLim span for visual slope calibration
slope = (ySpan / xSpan) * 1.35;
stepY = ySpan * 0.045;

bStart = yBottom - slope * xR;
bEnd   = yTop - slope * xL;
bVals  = bStart:stepY:bEnd;
for k = 1:numel(bVals)
    b = bVals(k);
    x1 = max(xL, (yBottom - b) / slope);
    x2 = min(xR, (yTop - b) / slope);
    if x2 > x1 + 1e-6
        line(ax, [x1, x2], [slope * x1 + b, slope * x2 + b], ...
            'Color', hatchCol * 0.5 + [0.5 0.5 0.5] * 0.5, 'LineWidth', 0.45, ...
            'HandleVisibility', 'off');
    end
end
end
