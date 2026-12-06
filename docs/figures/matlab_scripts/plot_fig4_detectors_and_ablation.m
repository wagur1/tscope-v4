function fig = plot_fig4_detectors_and_ablation(repoRoot, outDir)
%PLOT_FIG4_DETECTORS_AND_ABLATION Render T-SCOPE v4 5-detector zero-shot
%generalization and 8-variant ablation figure in native MATLAB HG2 style.
%
%   fig = PLOT_FIG4_DETECTORS_AND_ABLATION() reads verified Phase 4 JSON
%   reports from <repo-root> and exports a 300-DPI PNG figure
%   to <repo-root>/docs/figures.
%
%   fig = PLOT_FIG4_DETECTORS_AND_ABLATION(repoRoot, outDir) overrides the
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
m17 = readJsonStruct(fullfile(evalDir, 'eval_mot17_x265_ldp.json'));
if ~isfield(m17, 'num_clips') || m17.num_clips < 50
    gatePath = fullfile(char(repoRoot), 'outputs_v4_multidomain', 'gate_eval', 'eval_mot17_x265_ldp.json');
    if isfile(gatePath)
        m17 = readJsonStruct(gatePath);
    end
end
m20 = readJsonStruct(fullfile(evalDir, 'eval_mot20_x265_ldp.json'));
vd  = readJsonStruct(fullfile(evalDir, 'eval_visdrone_x265_ldp.json'));
kv  = readJsonStruct(fullfile(evalDir, 'eval_kitti_val_x265_ldp.json'));
km  = readJsonStruct(fullfile(evalDir, 'eval_kitti_mots_x265_ldp.json'));
dv  = readJsonStruct(fullfile(evalDir, 'eval_davis_x265_ldp.json'));
ms  = readJsonStruct(fullfile(evalDir, 'eval_mots20_11_x265_ldp.json'));

% --- Panel (a): 5-Detector Zero-Shot across MOT17 (51c) & MOT20 (30c) ---
detShortLabels = { ...
    'FRCNN\newline(Teacher)', ...
    'YOLOv8s\newline(ZS)', ...
    'RT-DETR\newline(ZS)', ...
    'RetinaNet\newline(ZS)', ...
    'FCOS\newline(ZS)'};
detMetricKeys = { ...
    'bdbr_frcnn_ap50', ...
    'bdbr_yolov8s_ap50', ...
    'bdbr_rtdetr_ap50', ...
    'bdbr_retinanet_ap50', ...
    'bdbr_fcos_ap50'};

xDetLabels = cell(1, 10);
detReports = cell(1, 10);
detKeysAll = cell(1, 10);
for i = 1:5
    xDetLabels{i}     = [detShortLabels{i} '\newlineM17'];
    xDetLabels{i + 5} = [detShortLabels{i} '\newlineM20'];
    detReports{i}     = m17;
    detReports{i + 5} = m20;
    detKeysAll{i}     = detMetricKeys{i};
    detKeysAll{i + 5} = detMetricKeys{i};
end

detMethodKeys = { ...
    'official_miccunifi_scope', ...
    'v4_resnet18_iwa', ...
    'v4_resnet18_full'};
detBdbrMat = nan(10, 3);
for i = 1:10
    for k = 1:3
        detBdbrMat(i, k) = getMethodMetric(detReports{i}, detMethodKeys{k}, detKeysAll{i});
    end
end
detSavMat = -detBdbrMat;

% --- Panel (b): 8-Variant Ablation Progression ---
deltaChar = char(916);
variantKeys = { ...
    'v3_mot17_iwa', ...
    'v3_mot17_full', ...
    'v3_unet_md_iwa', ...
    'v3_unet_md_full', ...
    'v4_resnet18_spatial_only', ...
    'v4_resnet18_wo_ctu', ...
    'v4_resnet18_iwa', ...
    'v4_resnet18_full'};
variantLabels = { ...
    'v3 MOT17 IWA', ...
    'v3 MOT17 Full', ...
    'v3 MD IWA', ...
    'v3 MD Full', ...
    'v4 Spatial (no MC/GRU)', ...
    sprintf('v4 w/o QG %sQP', deltaChar), ...
    'T-SCOPE IWA (v4)', ...
    'T-SCOPE Full (v4)'};

nVar = numel(variantKeys);
ablatBdbrMat = nan(nVar, 2); % [Mean Det (4 sets), Mean InstSeg (3 sets)]
for i = 1:nVar
    vk = variantKeys{i};
    dVals = [ ...
        getMethodMetric(m17, vk, 'bdbr_frcnn_ap50'), ...
        getMethodMetric(m20, vk, 'bdbr_frcnn_ap50'), ...
        getMethodMetric(vd,  vk, 'bdbr_frcnn_ap50'), ...
        getMethodMetric(kv,  vk, 'bdbr_frcnn_ap50')];
    sVals = [ ...
        getMethodMetric(km, vk, 'bdbr_maskrcnn_mask_ap50'), ...
        getMethodMetric(dv, vk, 'bdbr_maskrcnn_jf'), ...
        getMethodMetric(ms, vk, 'bdbr_maskrcnn_mask_ap50')];
    ablatBdbrMat(i, 1) = mean(dVals);
    ablatBdbrMat(i, 2) = mean(sVals);
end
ablatSavMat = -ablatBdbrMat;

% --- MATLAB lines(7) color palette & HG2 styling ---
cBlue     = [0.0000 0.4470 0.7410]; % #0072BD T-SCOPE Full / Mean Detection
cOrange   = [0.8500 0.3250 0.0980]; % #D95319 T-SCOPE IWA / Mean InstSeg
cYellow   = [0.9290 0.6940 0.1250]; % #EDB120 Official SCOPE
cBurgundy = [0.6350 0.0780 0.1840]; % #A2142F Negative-savings labels
cInk      = [0.1490 0.1490 0.1490]; % #262626 HG2 spine/text ink

fig = figure( ...
    'Color', 'w', ...
    'Units', 'inches', ...
    'Position', [1.0, 1.0, 16.8, 5.8], ...
    'PaperPositionMode', 'auto', ...
    'Visible', 'off');
tl = tiledlayout(fig, 1, 11, 'TileSpacing', 'compact', 'Padding', 'compact');

% =========================================================================
% Panel (a): 5-Detector Zero-Shot Generalization
% =========================================================================
ax1 = nexttile(tl, [1, 6]);
hold(ax1, 'on');

xDet = 1:10;
b1 = bar(ax1, xDet, detSavMat, 0.80, 'grouped');
detColors = {cYellow, cOrange, cBlue};
detNames = { ...
    'Official SCOPE (arXiv ''26)', ...
    'T-SCOPE IWA (Ours, >198 FPS)', ...
    'T-SCOPE Full (Ours, Max Comp.)'};

for k = 1:3
    b1(k).FaceColor = detColors{k};
    b1(k).EdgeColor = cInk;
    b1(k).LineWidth = 0.6;
    b1(k).DisplayName = detNames{k};
end

yline(ax1, 0.0, '-', 'Color', cInk, 'LineWidth', 0.9, 'HandleVisibility', 'off');
xline(ax1, 5.5, '--', 'Color', [0.35 0.35 0.35], 'LineWidth', 1.1, 'HandleVisibility', 'off');

for k = 1:3
    xPts = b1(k).XEndPoints;
    yPts = b1(k).YEndPoints;
    isOurs = (k >= 2);
    for i = 1:10
        vBdbr = detBdbrMat(i, k);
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
            text(ax1, xPts(i), vSav + 0.95, lblStr, ...
                'HorizontalAlignment', 'left', ...
                'VerticalAlignment', 'middle', ...
                'Rotation', 90, ...
                'FontName', 'Arial', ...
                'FontSize', 6.8, ...
                'FontWeight', fw, ...
                'Color', cInk);
        else
            text(ax1, xPts(i), vSav - 1.05, lblStr, ...
                'HorizontalAlignment', 'right', ...
                'VerticalAlignment', 'middle', ...
                'Rotation', 90, ...
                'FontName', 'Arial', ...
                'FontSize', 6.8, ...
                'FontWeight', 'normal', ...
                'Color', cBurgundy);
        end
    end
end

m17Clips = 51;
if isfield(m17, 'num_clips') && isnumeric(m17.num_clips)
    m17Clips = round(double(m17.num_clips));
end
m20Clips = 30;
if isfield(m20, 'num_clips') && isnumeric(m20.num_clips)
    m20Clips = round(double(m20.num_clips));
end
text(ax1, 3.0, 49.0, sprintf('MOT17-test (%dc)', m17Clips), ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
    'FontName', 'Arial', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', cInk);
text(ax1, 8.0, 49.0, sprintf('MOT20 Zero-Shot (%dc)', m20Clips), ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
    'FontName', 'Arial', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', cInk);

xlim(ax1, [0.40, 10.60]);
ylim(ax1, [-17, 54]);
xticks(ax1, xDet);
xticklabels(ax1, xDetLabels);
yticks(ax1, -10:10:50);
applyHg2Axes(ax1, cInk, false, true);
ax1.FontSize = 8.4;
ylabel(ax1, 'Bitrate Savings vs. HEVC/H.265 (libx265) Anchor (-BD-BR, %)', ...
    'FontName', 'Arial', 'FontSize', 10.5, 'Color', cInk);
title(ax1, '(a) Zero-Shot Generalization Across 5 Detector Families', ...
    'FontName', 'Arial', 'FontSize', 11.0, 'FontWeight', 'bold', 'Color', cInk);

leg1 = legend(ax1, b1, detNames, 'Location', 'southeast');
styleHg2Legend(leg1, cInk, 8.3);
hold(ax1, 'off');

% =========================================================================
% Panel (b): 8-Variant Architecture, Multi-Domain & Component Ablation
% =========================================================================
ax2 = nexttile(tl, [1, 5]);
hold(ax2, 'on');

xVar = 1:nVar;
b2 = bar(ax2, xVar, ablatSavMat, 0.78, 'grouped');
ablatColors = {cBlue, cOrange};
ablatNames = { ...
    'Mean Detection Savings (4 Datasets)', ...
    'Mean InstSeg Savings (3 Datasets)'};

for k = 1:2
    b2(k).FaceColor = ablatColors{k};
    b2(k).EdgeColor = cInk;
    b2(k).LineWidth = 0.6;
    b2(k).DisplayName = ablatNames{k};
end

yline(ax2, 0.0, '-', 'Color', cInk, 'LineWidth', 0.9, 'HandleVisibility', 'off');

for k = 1:2
    xPts = b2(k).XEndPoints;
    yPts = b2(k).YEndPoints;
    for i = 1:nVar
        vBdbr = ablatBdbrMat(i, k);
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
            text(ax2, xPts(i), vSav + 0.85, lblStr, ...
                'HorizontalAlignment', 'left', ...
                'VerticalAlignment', 'middle', ...
                'Rotation', 90, ...
                'FontName', 'Arial', ...
                'FontSize', 7.3, ...
                'FontWeight', 'bold', ...
                'Color', cInk);
        else
            text(ax2, xPts(i), vSav - 0.95, lblStr, ...
                'HorizontalAlignment', 'right', ...
                'VerticalAlignment', 'middle', ...
                'Rotation', 90, ...
                'FontName', 'Arial', ...
                'FontSize', 7.3, ...
                'FontWeight', 'bold', ...
                'Color', cBurgundy);
        end
    end
end

xlim(ax2, [0.40, nVar + 0.60]);
ylim(ax2, [0, 48]);
xticks(ax2, xVar);
xticklabels(ax2, variantLabels);
xtickangle(ax2, 28);
yticks(ax2, 0:10:40);
applyHg2Axes(ax2, cInk, false, true);
ax2.FontSize = 8.8;
ylabel(ax2, 'Mean Bitrate Savings (-BD-BR, %)', ...
    'FontName', 'Arial', 'FontSize', 10.5, 'Color', cInk);
title(ax2, '(b) Architecture, Multi-Domain & Component Ablation (vs. HEVC/H.265)', ...
    'FontName', 'Arial', 'FontSize', 11.0, 'FontWeight', 'bold', 'Color', cInk);

leg2 = legend(ax2, b2, ablatNames, 'Location', 'northwest');
styleHg2Legend(leg2, cInk, 8.5);
hold(ax2, 'off');

% --- Export 300-DPI PNG (PNG-only) ---
outDirChar = char(outDir);
if ~isfolder(outDirChar)
    mkdir(outDirChar);
end
outPng = fullfile(outDirChar, 'fig_v4_detectors_and_ablation.png');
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

function applyHg2Axes(ax, cInk, showXGrid, showYGrid)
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
ax.YMinorGrid = 'off';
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
