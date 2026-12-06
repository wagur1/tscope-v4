function fig = plot_fig1_multidomain_comparison(repoRoot, outDir)
%PLOT_FIG1_MULTIDOMAIN_COMPARISON Render T-SCOPE v4 multi-domain BD-BR and
%multi-resolution throughput figure in native MATLAB HG2 publication style.
%
%   fig = PLOT_FIG1_MULTIDOMAIN_COMPARISON() reads verified Phase 4 JSON
%   reports from <repo-root> and exports a 300-DPI PNG figure
%   to <repo-root>/docs/figures.
%
%   fig = PLOT_FIG1_MULTIDOMAIN_COMPARISON(repoRoot, outDir) overrides the
%   repository root and output directory.
%
%   Requirements: Base MATLAB R2020b-R2026a (zero toolboxes).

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

% --- Load verified evaluation reports ---
evalDir = fullfile(char(repoRoot), 'outputs_v4_multidomain', 'eval_reports');
mot17 = readJsonStruct(fullfile(evalDir, 'eval_mot17_x265_ldp.json'));
if ~isfield(mot17, 'num_clips') || mot17.num_clips < 50
    gatePath = fullfile(char(repoRoot), 'outputs_v4_multidomain', 'gate_eval', 'eval_mot17_x265_ldp.json');
    if isfile(gatePath)
        mot17 = readJsonStruct(gatePath);
    end
end
mot20     = readJsonStruct(fullfile(evalDir, 'eval_mot20_x265_ldp.json'));
visdrone  = readJsonStruct(fullfile(evalDir, 'eval_visdrone_x265_ldp.json'));
kittiVal  = readJsonStruct(fullfile(evalDir, 'eval_kitti_val_x265_ldp.json'));
uaDetrac  = readJsonStruct(fullfile(evalDir, 'eval_ua_detrac_x265_ldp.json'));
kittiMots = readJsonStruct(fullfile(evalDir, 'eval_kitti_mots_x265_ldp.json'));
davis     = readJsonStruct(fullfile(evalDir, 'eval_davis_x265_ldp.json'));
mots20    = readJsonStruct(fullfile(evalDir, 'eval_mots20_11_x265_ldp.json'));
multires  = readJsonStruct(fullfile(evalDir, 'eval_multires_latency.json'));
h2cSum    = readJsonStruct(fullfile(char(repoRoot), 'outputs_how2compress_vs_tscope', 'comparison_summary.json'));

% --- Panel (a): 8-benchmark BD-BR values (%) ---
scopeMot17 = getMethodMetric(mot17, 'official_miccunifi_scope', 'bdbr_frcnn_ap50');
if isnan(scopeMot17)
    scopeMot17 = lookupH2cMetric(h2cSum, 'Official SCOPE (arXiv 2026)', 'bdbr_tot_fr50');
end
h2cMot17 = lookupH2cMetric(h2cSum, 'How2Compress-Orig (Bridge Bidir)', 'bdbr_tot_fr50');

reports = {mot17, mot20, visdrone, kittiVal, uaDetrac, kittiMots, davis, mots20};
metricKeys = { ...
    'bdbr_frcnn_ap50', ...
    'bdbr_frcnn_ap50', ...
    'bdbr_frcnn_ap50', ...
    'bdbr_frcnn_ap50', ...
    'bdbr_frcnn_ap50', ...
    'bdbr_maskrcnn_mask_ap50', ...
    'bdbr_maskrcnn_jf', ...
    'bdbr_maskrcnn_mask_ap50'};
benchLabels = { ...
    'MOT17\newline(FR50)', ...
    'MOT20\newline(FR50)', ...
    'VisDrone\newline(FR50)', ...
    'KITTI-val\newline(FR50)', ...
    'UA-DETRAC\newline(FR50)', ...
    'KITTI-MOTS\newline(MR50)', ...
    'DAVIS-17\newline(J&F)', ...
    'MOTS20-11\newline(MR50)'};

nBench = numel(reports);
bdbrMat = nan(nBench, 4); % [Official SCOPE, H2C-Orig, T-SCOPE IWA, T-SCOPE Full]
for i = 1:nBench
    mk = metricKeys{i};
    if i == 1
        bdbrMat(i, 1) = scopeMot17;
        bdbrMat(i, 2) = h2cMot17;
    else
        bdbrMat(i, 1) = getMethodMetric(reports{i}, 'official_miccunifi_scope', mk);
    end
    bdbrMat(i, 3) = getMethodMetric(reports{i}, 'v4_resnet18_iwa', mk);
    bdbrMat(i, 4) = getMethodMetric(reports{i}, 'v4_resnet18_full', mk);
end
savingsMat = -bdbrMat; % Positive height = bitrate savings (-BD-BR, %)

% --- Panel (b): Multi-resolution throughput & GMACs ---
resKeys = {'384p', '480p', '720p', '1080p'};
nRes = numel(resKeys);
fullFps = zeros(1, nRes);
iwaFps  = zeros(1, nRes);
fullGm  = zeros(1, nRes);
iwaGm   = zeros(1, nRes);
for i = 1:nRes
    rField = matlab.lang.makeValidName(resKeys{i});
    mEntry = multires.(rField).models;
    fullFps(i) = double(mEntry.v4_resnet18_full.fps);
    iwaFps(i)  = double(mEntry.v4_resnet18_iwa.fps);
    fullGm(i)  = double(mEntry.v4_resnet18_full.gmacs_per_frame);
    iwaGm(i)   = double(mEntry.v4_resnet18_iwa.gmacs_per_frame);
end

% --- MATLAB lines(7) color palette & HG2 styling ---
cBlue     = [0.0000 0.4470 0.7410]; % #0072BD T-SCOPE Full
cOrange   = [0.8500 0.3250 0.0980]; % #D95319 T-SCOPE IWA
cYellow   = [0.9290 0.6940 0.1250]; % #EDB120 Official SCOPE
cPurple   = [0.4940 0.1840 0.5560]; % #7E2F8E How2Compress-Orig
cBurgundy = [0.6350 0.0780 0.1840]; % #A2142F 115 FPS reference & negative labels
cInk      = [0.1490 0.1490 0.1490]; % #262626 HG2 spine/text ink

fig = figure( ...
    'Color', 'w', ...
    'Units', 'inches', ...
    'Position', [1.0, 1.0, 15.4, 5.8], ...
    'PaperPositionMode', 'auto', ...
    'Visible', 'off');
tl = tiledlayout(fig, 1, 5, 'TileSpacing', 'compact', 'Padding', 'compact');

% =========================================================================
% Panel (a): 8-Benchmark Multi-Domain BD-BR Savings
% =========================================================================
ax1 = nexttile(tl, [1, 3]);
hold(ax1, 'on');

xBench = 1:nBench;
b = bar(ax1, xBench, savingsMat, 0.84, 'grouped');
seriesColors = {cYellow, cPurple, cOrange, cBlue};
seriesNames = { ...
    'Official SCOPE (arXiv ''26)', ...
    'How2Compress-Orig (70/30)', ...
    'T-SCOPE IWA (Ours, >198 FPS)', ...
    'T-SCOPE Full (Ours, Max Comp.)'};

for k = 1:4
    b(k).FaceColor = seriesColors{k};
    b(k).EdgeColor = cInk;
    b(k).LineWidth = 0.6;
    b(k).DisplayName = seriesNames{k};
end

yline(ax1, 0.0, '-', 'Color', cInk, 'LineWidth', 0.9, 'HandleVisibility', 'off');

% Rotated 1-decimal BD-BR value labels (half-away-from-zero via round(v,1))
for k = 1:4
    xPts = b(k).XEndPoints;
    yPts = b(k).YEndPoints;
    isOurs = (k >= 3);
    for i = 1:nBench
        vBdbr = bdbrMat(i, k);
        vSav  = yPts(i);
        if isnan(vBdbr) || isnan(vSav)
            continue;
        end
        vDisp = round(vBdbr, 1);
        if vDisp == 0
            vDisp = 0.0;
        end
        lblStr = sprintf('%+.1f%%', vDisp);
        if vSav >= 0
            fw = 'normal';
            if isOurs
                fw = 'bold';
            end
            text(ax1, xPts(i), vSav + 1.25, lblStr, ...
                'HorizontalAlignment', 'left', ...
                'VerticalAlignment', 'middle', ...
                'Rotation', 90, ...
                'FontName', 'Arial', ...
                'FontSize', 7.2, ...
                'FontWeight', fw, ...
                'Color', cInk);
        else
            text(ax1, xPts(i), vSav - 1.35, lblStr, ...
                'HorizontalAlignment', 'right', ...
                'VerticalAlignment', 'middle', ...
                'Rotation', 90, ...
                'FontName', 'Arial', ...
                'FontSize', 7.2, ...
                'FontWeight', 'normal', ...
                'Color', cBurgundy);
        end
    end
end

xlim(ax1, [0.42, nBench + 0.58]);
ylim(ax1, [-16, 78]);
xticks(ax1, xBench);
xticklabels(ax1, benchLabels);
yticks(ax1, -10:10:70);
applyHg2Axes(ax1, cInk, false, true, false);
ylabel(ax1, 'Bitrate Savings vs. HEVC/H.265 (libx265) Anchor (-BD-BR, %)', ...
    'FontName', 'Arial', 'FontSize', 10.5, 'Color', cInk);
title(ax1, '(a) 8-Benchmark Multi-Domain BD-BR Savings (HEVC/H.265 libx265 LDP, GOP=32)', ...
    'FontName', 'Arial', 'FontSize', 11.0, 'FontWeight', 'bold', 'Color', cInk);

leg1 = legend(ax1, b, seriesNames, 'Location', 'northwest');
styleHg2Legend(leg1, cInk, 8.6);
hold(ax1, 'off');

% =========================================================================
% Panel (b): Multi-Resolution Throughput Scaling (Log Scale)
% =========================================================================
ax2 = nexttile(tl, [1, 2]);
hold(ax2, 'on');
ax2.YScale = 'log';

rx = 1:nRes;
hIwa = semilogy(ax2, rx, iwaFps, '-o', ...
    'Color', cOrange, ...
    'LineWidth', 2.0, ...
    'MarkerSize', 7.0, ...
    'MarkerFaceColor', cOrange, ...
    'MarkerEdgeColor', 'w', ...
    'DisplayName', sprintf('T-SCOPE IWA (GOP QP Reuse, 30.3%s < GMACs)', char(215)));
hFull = semilogy(ax2, rx, fullFps, '-s', ...
    'Color', cBlue, ...
    'LineWidth', 2.0, ...
    'MarkerSize', 6.8, ...
    'MarkerFaceColor', cBlue, ...
    'MarkerEdgeColor', 'w', ...
    'DisplayName', 'T-SCOPE Full (Per-Frame MC+GRU)');
hRef = yline(ax2, 115.0, '--', ...
    'Color', cBurgundy, ...
    'LineWidth', 1.4, ...
    'DisplayName', 'Real-Time Target (>115 FPS)');

multChar = char(215);
for i = 1:nRes
    spd = iwaFps(i) / fullFps(i);
    iwaLbl = sprintf('%.1f FPS\n(%.1fG | %.1f%s)', ...
        round(iwaFps(i), 1), round(iwaGm(i), 1), round(spd, 1), multChar);
    text(ax2, rx(i), iwaFps(i) * 1.24, iwaLbl, ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'FontName', 'Arial', ...
        'FontSize', 7.8, ...
        'FontWeight', 'bold', ...
        'Color', cOrange);

    fullLbl = sprintf('%.1f FPS\n(%.0fG)', ...
        round(fullFps(i), 1), round(fullGm(i), 0));
    if i == 1
        % Place 384p Full callout above marker so it never crosses the 115 FPS line
        text(ax2, rx(i), fullFps(i) * 1.26, fullLbl, ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'FontName', 'Arial', ...
            'FontSize', 7.8, ...
            'FontWeight', 'bold', ...
            'Color', cBlue);
    else
        text(ax2, rx(i), fullFps(i) * 0.72, fullLbl, ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'top', ...
            'FontName', 'Arial', ...
            'FontSize', 7.8, ...
            'FontWeight', 'bold', ...
            'Color', cBlue);
    end
end

resTickLabels = { ...
    sprintf('384p\\newline(640%s384)', multChar), ...
    sprintf('480p\\newline(848%s480)', multChar), ...
    sprintf('720p\\newline(1280%s720)', multChar), ...
    sprintf('1080p\\newline(1920%s1088)', multChar)};
xlim(ax2, [0.50, 4.50]);
ylim(ax2, [5.5, 2800]);
xticks(ax2, rx);
xticklabels(ax2, resTickLabels);
yticks(ax2, [10, 100, 1000]);
applyHg2Axes(ax2, cInk, true, true, true);
ax2.YScale = 'log';
ylabel(ax2, 'GPU Throughput (FPS, log scale)', ...
    'FontName', 'Arial', 'FontSize', 10.5, 'Color', cInk);
title(ax2, '(b) Multi-Resolution Throughput on RTX PRO 6000', ...
    'FontName', 'Arial', 'FontSize', 11.0, 'FontWeight', 'bold', 'Color', cInk);

leg2 = legend(ax2, [hIwa, hFull, hRef], 'Location', 'southwest');
styleHg2Legend(leg2, cInk, 8.2);
hold(ax2, 'off');

% --- Export 300-DPI PNG (PNG-only) ---
outDirChar = char(outDir);
if ~isfolder(outDirChar)
    mkdir(outDirChar);
end
outPng = fullfile(outDirChar, 'fig_v4_multidomain_comparison.png');
exportgraphics(fig, outPng, 'Resolution', 300, 'BackgroundColor', 'white');
fprintf('Saved %s\n', outPng);

if nargout == 0
    close(fig);
end
end

% =========================================================================
% Local Helper Functions
% =========================================================================
function data = readJsonStruct(filePath)
if ~isfile(filePath)
    error('tscope:MissingJson', 'Required JSON report not found: %s', filePath);
end
data = jsondecode(fileread(filePath));
end

function val = getMethodMetric(rep, methodName, metricKey)
val = NaN;
if isstruct(rep) && isfield(rep, 'methods') && isfield(rep.methods, methodName)
    mStruct = rep.methods.(methodName);
    if isfield(mStruct, metricKey) && isnumeric(mStruct.(metricKey)) && isscalar(mStruct.(metricKey))
        val = double(mStruct.(metricKey));
    end
end
end

function val = lookupH2cMetric(h2cSum, targetLabel, fieldName)
val = NaN;
if ~isstruct(h2cSum) || ~isfield(h2cSum, 'unified_hevc_gop32_table')
    return;
end
tbl = h2cSum.unified_hevc_gop32_table;
if isstruct(tbl)
    for k = 1:numel(tbl)
        if strcmp(tbl(k).label, targetLabel) && isfield(tbl(k), fieldName)
            v = tbl(k).(fieldName);
            if isnumeric(v) && isscalar(v)
                val = double(v);
            end
            return;
        end
    end
elseif iscell(tbl)
    for k = 1:numel(tbl)
        row = tbl{k};
        if isstruct(row) && isfield(row, 'label') && strcmp(row.label, targetLabel) && isfield(row, fieldName)
            v = row.(fieldName);
            if isnumeric(v) && isscalar(v)
                val = double(v);
            end
            return;
        end
    end
end
end

function applyHg2Axes(ax, cInk, showXGrid, showYGrid, showYMinorGrid)
box(ax, 'on');
ax.Color = 'w';
ax.XColor = cInk;
ax.YColor = cInk;
ax.LineWidth = 0.85;
ax.TickDir = 'in';
ax.TickLength = [0.012, 0.025];
ax.FontName = 'Arial';
ax.FontSize = 9.0;
ax.TickLabelInterpreter = 'tex';
ax.Layer = 'bottom';
ax.GridColor = cInk;
ax.GridAlpha = 0.15;
ax.GridLineStyle = '-';
if showXGrid
    ax.XGrid = 'on';
else
    ax.XGrid = 'off';
end
if showYGrid
    ax.YGrid = 'on';
else
    ax.YGrid = 'off';
end
if showYMinorGrid
    ax.YMinorTick = 'on';
    ax.YMinorGrid = 'on';
    ax.MinorGridColor = cInk;
    ax.MinorGridAlpha = 0.07;
    ax.MinorGridLineStyle = '-';
else
    ax.YMinorGrid = 'off';
end
end

function styleHg2Legend(leg, cInk, fontSize)
leg.Box = 'on';
leg.Color = 'w';
leg.EdgeColor = cInk;
leg.LineWidth = 0.75;
leg.TextColor = cInk;
leg.FontName = 'Arial';
leg.FontSize = fontSize;
leg.Interpreter = 'none';
end
