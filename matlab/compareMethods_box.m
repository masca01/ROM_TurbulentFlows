%% ============================================================
% Compare POD vs beta-VAE using saved results (BOX TURBULENCE)
%
% Figure 1: Ek vs POD rank + VAE horizontal line
% Figure 2: ERR (SSE/EN) vs POD rank + VAE horizontal line
% Figure 3: Fields at tPlot: TRUE | POD | beta-VAE  (u, v, w rows)
% Figure 4: Error maps at tPlot: VAE err and POD err (u, v, w)
% Figure 5: Homogeneity/isotropy check — u_rms, v_rms, w_rms maps + ratios (raw/POD/VAE)
% Figure 6: Spatially-averaged RMS vs time  (stationarity check, raw/POD/VAE)
% Figure 7: 1D energy spectrum E(k)  (raw/POD/VAE + k^{-5/3})
% Figure 8: Velocity fluctuation PDFs  (raw/POD/VAE)
%
% Loads:
%   - resultsPOD_box.mat          from ROM_TurbulentFlows_bestModels
%   - bestModel_betaVAE_box_*.mat from ROM_TurbulentFlows_bestModels (via uigetfile)
%   - BOX_Turbulence data file    from ROM_TurbulentFlows_DATA       (via uigetfile)
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% -------------------- Locate folders --------------------
currentFile      = mfilename('fullpath');
codeFolder       = fileparts(currentFile);
root2Up          = fileparts(fileparts(codeFolder));
dataFolder       = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');
bestModelsFolder = fullfile(root2Up, 'ROM_TurbulentFlows_bestModels');

%% -------------------- Load POD results --------------------
podFile = fullfile(bestModelsFolder, 'resultsPOD_box.mat');
Sp  = load(podFile);
POD = Sp.resultsPOD_box;
fprintf("Loaded POD results: %s\n", podFile);

Nx = POD.Nx;
Nz = POD.Nz;

ranks        = POD.ranks(:);
EkPOD_u      = POD.Ek_u_ranks(:);
EkPOD_uvw    = POD.Ek_uvw_ranks(:);

%% -------------------- Load beta-VAE best model --------------------
[vaeFileName, vaeFilePath] = uigetfile( ...
    fullfile(bestModelsFolder, 'bestModel_betaVAE_box_*.mat'), ...
    'Select beta-VAE BOX best model');
if isequal(vaeFileName, 0)
    error('No VAE model selected.');
end
vaeFile = fullfile(vaeFilePath, vaeFileName);

Sv = load(vaeFile);

if isfield(Sv,"bestEnc"),   enc = Sv.bestEnc;
elseif isfield(Sv,"enc"),   enc = Sv.enc;
else, error("Encoder not found in %s.", vaeFile);
end

if isfield(Sv,"bestDec"),   dec = Sv.bestDec;
elseif isfield(Sv,"dec"),   dec = Sv.dec;
else, error("Decoder not found in %s.", vaeFile);
end

assert(isfield(Sv,"muC") && isfield(Sv,"stdC"), ...
    "muC/stdC not found in %s.", vaeFile);
muC  = Sv.muC;
stdC = Sv.stdC;

NxV = Nx; NzV = Nz;
if isfield(Sv,"Nx"), NxV = Sv.Nx; end
if isfield(Sv,"Nz"), NzV = Sv.Nz; end
assert(NxV==Nx && NzV==Nz, ...
    "VAE Nx,Nz (%d,%d) mismatch POD (%d,%d).", NxV,NzV,Nx,Nz);

latentDim = NaN; beta = NaN;
if isfield(Sv,"latentDim"), latentDim = Sv.latentDim; end
if isfield(Sv,"beta"),      beta      = Sv.beta;      end

fprintf("Loaded beta-VAE model: %s\n", vaeFile);
if ~isnan(latentDim) && ~isnan(beta)
    fprintf("beta-VAE: latentDim=%d | beta=%.4g\n", latentDim, beta);
end

%% -------------------- Load raw BOX dataset --------------------
boxFolder = fullfile(dataFolder, 'BOX_Turbulence');

[dataFileName, dataFilePath] = uigetfile( ...
    fullfile(boxFolder, '*.mat'), ...
    'Select BOX turbulence data file (U with 3 components)');
if isequal(dataFileName, 0)
    error('No data file selected.');
end
dataFile = fullfile(dataFilePath, dataFileName);

Sd = load(dataFile);
fprintf("Loaded dataset: %s\n", dataFile);

Tensor = getBoxTensor(Sd);   % [3, Nz, Nx, Nt]

C   = size(Tensor,1);
NzD = size(Tensor,2);
NxD = size(Tensor,3);
Nt  = size(Tensor,4);

assert(C==3,  "Expected Tensor with C=3 (u,v,w). Got C=%d.", C);
assert(NxD==Nx && NzD==Nz, ...
    "Tensor size mismatch with POD/VAE. Tensor=(%d,%d), POD/VAE=(%d,%d).", ...
    NxD,NzD,Nx,Nz);

fprintf("Tensor size = [%d, %d, %d, %d]  (C=3: u,v,w)\n", C, NzD, NxD, Nt);

% Data as [Nz, Nx, 3, Nt]
Data = permute(Tensor, [2 3 1 4]);

% Mean fields
uMean = mean(Data(:,:,1,:), 4);
vMean = mean(Data(:,:,2,:), 4);
wMean = mean(Data(:,:,3,:), 4);

DataFluc = Data;
DataFluc(:,:,1,:) = Data(:,:,1,:) - uMean;
DataFluc(:,:,2,:) = Data(:,:,2,:) - vMean;
DataFluc(:,:,3,:) = Data(:,:,3,:) - wMean;

% Normalize with VAE muC/stdC
DataN = Data;
for c = 1:3
    DataN(:,:,c,:) = (Data(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
end

%% -------------------- Choose evaluation indices --------------------
if isfield(POD,"evalIdx") && ~isempty(POD.evalIdx)
    evalIdx = POD.evalIdx(:);
else
    evalIdx = (1:Nt).';
end
evalIdx = evalIdx(evalIdx>=1 & evalIdx<=Nt);
fprintf("Evaluation snapshots: %d\n", numel(evalIdx));

%% -------------------- beta-VAE: Ek and ERR on evalIdx --------------------
[errVAE_u, errVAE_uvw] = computeErrVAE(enc, dec, DataN, DataFluc, ...
    muC, stdC, uMean, vMean, wMean, Nz, Nx, evalIdx);

EkVAE_u   = (1 - errVAE_u)   * 100;
EkVAE_uvw = (1 - errVAE_uvw) * 100;

fprintf("\n=== beta-VAE metrics on eval set ===\n");
fprintf("Ek_u   = %.2f%%\n",    EkVAE_u);
fprintf("Ek_uvw = %.2f%%\n",    EkVAE_uvw);
fprintf("err_u  = %.6f  (SSE/EN)\n",  errVAE_u);
fprintf("err_uvw= %.6f  (SSE/EN)\n\n", errVAE_uvw);

%% -------------------- POD: ERR vs rank on SAME evalIdx --------------------
[errPOD_u_r, errPOD_uvw_r] = computeErrPOD(POD, Tensor, evalIdx);

%% -------------------- Figure 1: Ek vs POD rank + VAE lines --------------------
figure('Name','Ek comparison: POD vs beta-VAE (BOX)','Color','w');
plot(ranks, EkPOD_u,   'o-', 'LineWidth', 1.5); hold on;
plot(ranks, EkPOD_uvw, 's-', 'LineWidth', 1.5);
%yline(EkVAE_u,   '--', sprintf('beta-VAE Ek_u = %.2f%%',    EkVAE_u),   'LineWidth', 1.5);
yline(EkVAE_uvw, '--', sprintf('z = 5 beta-VAE Ek_{uvw} = %.2f%%', EkVAE_uvw), 'LineWidth', 1.5);
error10 = 92.25;
yline(error10, '--', sprintf('z = 10 beta-VAE Ek_{uvw} = %.2f%%', error10), 'LineWidth', 1.5);
grid on; xlabel('POD rank r'); ylabel('E_k (%)');
title('Energy reconstruction comparison — BOX turbulence (fluctuations)');
legend("POD Ek_u","POD Ek_{uvw}",'Location','best');

%% -------------------- Figure 2: ERR vs POD rank + VAE lines --------------------
figure('Name','Error comparison: POD vs beta-VAE (BOX)','Color','w');
plot(ranks, errPOD_u_r,   'o-', 'LineWidth', 1.5); hold on;
plot(ranks, errPOD_uvw_r, 's-', 'LineWidth', 1.5);
%yline(errVAE_u,   '--', sprintf('beta-VAE err_u = %.4f',    errVAE_u),   'LineWidth', 1.5);
yline(errVAE_uvw, '--', sprintf('beta-VAE err_{uvw} = %.4f', errVAE_uvw), 'LineWidth', 1.5);
grid on; xlabel('POD rank r'); ylabel('Normalized reconstruction error (SSE/EN)');
title('Reconstruction error on fluctuations — BOX turbulence (lower is better)');
legend("POD err_u","POD err_{uvw}",'Location','best');

%% -------------------- tPlot snapshot and reconstructions --------------------
if isfield(POD,"tPlot"),      tPlot = POD.tPlot;
elseif isfield(POD,"kPlot"),  tPlot = POD.kPlot;
else,                          tPlot = 1;
end
tPlot = max(1, min(Nt, tPlot));

% VAE reconstruction
[uRecVAE, vRecVAE, wRecVAE, uTrue, vTrue, wTrue] = reconstructOneVAE( ...
    enc, dec, DataN, Data, muC, stdC, Nz, Nx, tPlot);

% POD rank = latent space dimension of the beta-VAE
rBest = latentDim;

[uRecPOD, vRecPOD, wRecPOD] = reconstructOnePOD(POD, tPlot, rBest);

%% -------------------- Figure 3: TRUE | POD | beta-VAE (u, v, w rows) --------------------
clim_u = [min(uTrue(:)) max(uTrue(:))];
clim_v = [min(vTrue(:)) max(vTrue(:))];
clim_w = [min(wTrue(:)) max(wTrue(:))];

figure('Name','Fields at tPlot: TRUE vs POD vs beta-VAE (BOX)','Color','w');
tiledlayout(3, 3, "Padding","compact","TileSpacing","compact");

% u row
nexttile; imagesc(uTrue);    axis image; colormap(gca, redblue); colorbar; title(sprintf('u TRUE (t=%d)', tPlot)); clim(clim_u);
nexttile; imagesc(uRecPOD);  axis image; colormap(gca, redblue); colorbar; title(sprintf('u POD (r=%d)', rBest));  clim(clim_u);
nexttile; imagesc(uRecVAE);  axis image; colormap(gca, redblue); colorbar; title('u beta-VAE');                    clim(clim_u);

% v row
nexttile; imagesc(vTrue);    axis image; colormap(gca, redblue); colorbar; title('v TRUE');                        clim(clim_v);
nexttile; imagesc(vRecPOD);  axis image; colormap(gca, redblue); colorbar; title(sprintf('v POD (r=%d)', rBest));  clim(clim_v);
nexttile; imagesc(vRecVAE);  axis image; colormap(gca, redblue); colorbar; title('v beta-VAE');                    clim(clim_v);

% w row
nexttile; imagesc(wTrue);    axis image; colormap(gca, redblue); colorbar; title('w TRUE');                        clim(clim_w);
nexttile; imagesc(wRecPOD);  axis image; colormap(gca, redblue); colorbar; title(sprintf('w POD (r=%d)', rBest));  clim(clim_w);
nexttile; imagesc(wRecVAE);  axis image; colormap(gca, redblue); colorbar; title('w beta-VAE');                    clim(clim_w);

sgtitle(sprintf('BOX snapshot t=%d | POD r=%d vs beta-VAE', tPlot, rBest));

%% -------------------- Figure 4: Error maps --------------------
eu_vae = double(uRecVAE) - double(uTrue);
eu_pod = double(uRecPOD) - double(uTrue);
ev_vae = double(vRecVAE) - double(vTrue);
ev_pod = double(vRecPOD) - double(vTrue);
ew_vae = double(wRecVAE) - double(wTrue);
ew_pod = double(wRecPOD) - double(wTrue);

absMax4 = max(abs([eu_vae(:); eu_pod(:); ev_vae(:); ev_pod(:); ew_vae(:); ew_pod(:)]));
clim4   = [-absMax4, absMax4];

figure('Name','Error maps at tPlot: beta-VAE vs POD (BOX)','Color','w');
tiledlayout(3, 2, "Padding","compact","TileSpacing","compact");

nexttile; imagesc(eu_vae); axis image; colormap(gca, redblue); colorbar; clim(clim4); title('u VAE error');
nexttile; imagesc(eu_pod); axis image; colormap(gca, redblue); colorbar; clim(clim4); title(sprintf('u POD error (r=%d)', rBest));

nexttile; imagesc(ev_vae); axis image; colormap(gca, redblue); colorbar; clim(clim4); title('v VAE error');
nexttile; imagesc(ev_pod); axis image; colormap(gca, redblue); colorbar; clim(clim4); title(sprintf('v POD error (r=%d)', rBest));

nexttile; imagesc(ew_vae); axis image; colormap(gca, redblue); colorbar; clim(clim4); title('w VAE error');
nexttile; imagesc(ew_pod); axis image; colormap(gca, redblue); colorbar; clim(clim4); title(sprintf('w POD error (r=%d)', rBest));

sgtitle(sprintf('Error maps at t=%d — BOX turbulence (TOTAL fields)', tPlot));

%% -------------------- Summary --------------------
fprintf("=== Summary ===\n");
fprintf("Snapshot tPlot = %d\n", tPlot);
fprintf("Chosen POD rank for field compare: rBest=%d (= beta-VAE latentDim)\n", rBest);
fprintf("beta-VAE: Ek_u=%.2f%%, Ek_uvw=%.2f%% | err_u=%.6f, err_uvw=%.6f\n", ...
    EkVAE_u, EkVAE_uvw, errVAE_u, errVAE_uvw);

%% ============================================================
%% -------------------- Turbulence statistics comparison --------------------
%  Figure 5: Homogeneity/isotropy check  [u_rms, v_rms, w_rms, ratios] x [raw, POD, VAE]
%  Figure 6: Spatially-averaged RMS vs time   (raw, POD, VAE)
%  Figure 7: 1D energy spectrum E(k)          (raw, POD, VAE + k^{-5/3})
%  Figure 8: Velocity fluctuation PDFs u'     (raw, POD, VAE)
%% ============================================================

%% ---------- Parameters for statistics ----------
nStats = Nt;   % use all snapshots
nBins  = 80;

x_pts = POD.x_points(:).';
z_pts = POD.z_points(:).';
[Xg, Zg] = meshgrid(x_pts, z_pts);
dx_s = mean(diff(x_pts));

Nfft   = Nx;
kx_all = (0:Nfft-1) / (Nfft * dx_s);
kx_pos = kx_all(1:floor(Nfft/2)+1);
Nk     = numel(kx_pos);

fprintf("\nComputing turbulence statistics on all %d snapshots...\n", nStats);

%% ---------- Pass 1: time-means ----------
uMean_raw = zeros(Nz, Nx); vMean_raw = zeros(Nz, Nx); wMean_raw = zeros(Nz, Nx);
uMean_pod = zeros(Nz, Nx); vMean_pod = zeros(Nz, Nx); wMean_pod = zeros(Nz, Nx);
uMean_vae = zeros(Nz, Nx); vMean_vae = zeros(Nz, Nx); wMean_vae = zeros(Nz, Nx);

for ii = 1:nStats
    t = ii;
    uMean_raw = uMean_raw + squeeze(Data(:,:,1,t));
    vMean_raw = vMean_raw + squeeze(Data(:,:,2,t));
    wMean_raw = wMean_raw + squeeze(Data(:,:,3,t));

    [uP, vP, wP] = reconstructOnePOD(POD, t, rBest);
    uMean_pod = uMean_pod + double(uP);
    vMean_pod = vMean_pod + double(vP);
    wMean_pod = wMean_pod + double(wP);

    [uV, vV, wV] = reconstructOneVAEQuiet(enc, dec, DataN, muC, stdC, Nz, Nx, t);
    uMean_vae = uMean_vae + double(uV);
    vMean_vae = vMean_vae + double(vV);
    wMean_vae = wMean_vae + double(wV);
end

uMean_raw = uMean_raw/nStats; vMean_raw = vMean_raw/nStats; wMean_raw = wMean_raw/nStats;
uMean_pod = uMean_pod/nStats; vMean_pod = vMean_pod/nStats; wMean_pod = wMean_pod/nStats;
uMean_vae = uMean_vae/nStats; vMean_vae = vMean_vae/nStats; wMean_vae = wMean_vae/nStats;

%% ---------- Pass 2: RMS maps, spectrum, PDFs, RMS vs time ----------
u2Sum_raw = zeros(Nz,Nx); v2Sum_raw = zeros(Nz,Nx); w2Sum_raw = zeros(Nz,Nx);
u2Sum_pod = zeros(Nz,Nx); v2Sum_pod = zeros(Nz,Nx); w2Sum_pod = zeros(Nz,Nx);
u2Sum_vae = zeros(Nz,Nx); v2Sum_vae = zeros(Nz,Nx); w2Sum_vae = zeros(Nz,Nx);

Eu_raw = zeros(Nk,1); Ev_raw = zeros(Nk,1); Ew_raw = zeros(Nk,1);
Eu_pod = zeros(Nk,1); Ev_pod = zeros(Nk,1); Ew_pod = zeros(Nk,1);
Eu_vae = zeros(Nk,1); Ev_vae = zeros(Nk,1); Ew_vae = zeros(Nk,1);

uRMS_t_raw = zeros(nStats,1); vRMS_t_raw = zeros(nStats,1); wRMS_t_raw = zeros(nStats,1);
uRMS_t_pod = zeros(nStats,1); vRMS_t_pod = zeros(nStats,1); wRMS_t_pod = zeros(nStats,1);
uRMS_t_vae = zeros(nStats,1); vRMS_t_vae = zeros(nStats,1); wRMS_t_vae = zeros(nStats,1);

pdf_stride = max(1, floor(nStats / 50));
pdfBuf_raw = []; pdfBuf_pod = []; pdfBuf_vae = [];

for ii = 1:nStats
    t = ii;

    % Raw fluctuations
    uRf = double(squeeze(Data(:,:,1,t))) - uMean_raw;
    vRf = double(squeeze(Data(:,:,2,t))) - vMean_raw;
    wRf = double(squeeze(Data(:,:,3,t))) - wMean_raw;

    % POD fluctuations
    [uPr, vPr, wPr] = reconstructOnePOD(POD, t, rBest);
    uPf = double(uPr) - uMean_pod;
    vPf = double(vPr) - vMean_pod;
    wPf = double(wPr) - wMean_pod;

    % VAE fluctuations
    [uVr, vVr, wVr] = reconstructOneVAEQuiet(enc, dec, DataN, muC, stdC, Nz, Nx, t);
    uVf = double(uVr) - uMean_vae;
    vVf = double(vVr) - vMean_vae;
    wVf = double(wVr) - wMean_vae;

    % RMS maps
    u2Sum_raw = u2Sum_raw + uRf.^2; v2Sum_raw = v2Sum_raw + vRf.^2; w2Sum_raw = w2Sum_raw + wRf.^2;
    u2Sum_pod = u2Sum_pod + uPf.^2; v2Sum_pod = v2Sum_pod + vPf.^2; w2Sum_pod = w2Sum_pod + wPf.^2;
    u2Sum_vae = u2Sum_vae + uVf.^2; v2Sum_vae = v2Sum_vae + vVf.^2; w2Sum_vae = w2Sum_vae + wVf.^2;

    % Spatially-averaged RMS vs time
    uRMS_t_raw(ii) = sqrt(mean(uRf(:).^2)); vRMS_t_raw(ii) = sqrt(mean(vRf(:).^2)); wRMS_t_raw(ii) = sqrt(mean(wRf(:).^2));
    uRMS_t_pod(ii) = sqrt(mean(uPf(:).^2)); vRMS_t_pod(ii) = sqrt(mean(vPf(:).^2)); wRMS_t_pod(ii) = sqrt(mean(wPf(:).^2));
    uRMS_t_vae(ii) = sqrt(mean(uVf(:).^2)); vRMS_t_vae(ii) = sqrt(mean(vVf(:).^2)); wRMS_t_vae(ii) = sqrt(mean(wVf(:).^2));

    % Energy spectrum — raw
    [Eu_raw, Ev_raw, Ew_raw] = addSpec(uRf, vRf, wRf, Nfft, Nk, Eu_raw, Ev_raw, Ew_raw);
    [Eu_pod, Ev_pod, Ew_pod] = addSpec(uPf, vPf, wPf, Nfft, Nk, Eu_pod, Ev_pod, Ew_pod);
    [Eu_vae, Ev_vae, Ew_vae] = addSpec(uVf, vVf, wVf, Nfft, Nk, Eu_vae, Ev_vae, Ew_vae);

    % PDF samples
    if mod(ii, pdf_stride) == 1
        pdfBuf_raw = [pdfBuf_raw; uRf(:)]; %#ok<AGROW>
        pdfBuf_pod = [pdfBuf_pod; uPf(:)]; %#ok<AGROW>
        pdfBuf_vae = [pdfBuf_vae; uVf(:)]; %#ok<AGROW>
    end
end

% Normalize
Eu_raw=Eu_raw/nStats; Ev_raw=Ev_raw/nStats; Ew_raw=Ew_raw/nStats;
Eu_pod=Eu_pod/nStats; Ev_pod=Ev_pod/nStats; Ew_pod=Ew_pod/nStats;
Eu_vae=Eu_vae/nStats; Ev_vae=Ev_vae/nStats; Ew_vae=Ew_vae/nStats;

E_raw = Eu_raw + Ev_raw + Ew_raw;
E_pod = Eu_pod + Ev_pod + Ew_pod;
E_vae = Eu_vae + Ev_vae + Ew_vae;

uRMS_map_raw = sqrt(u2Sum_raw/nStats); vRMS_map_raw = sqrt(v2Sum_raw/nStats); wRMS_map_raw = sqrt(w2Sum_raw/nStats);
uRMS_map_pod = sqrt(u2Sum_pod/nStats); vRMS_map_pod = sqrt(v2Sum_pod/nStats); wRMS_map_pod = sqrt(w2Sum_pod/nStats);
uRMS_map_vae = sqrt(u2Sum_vae/nStats); vRMS_map_vae = sqrt(v2Sum_vae/nStats); wRMS_map_vae = sqrt(w2Sum_vae/nStats);

isoRaw_uw = uRMS_map_raw ./ max(wRMS_map_raw, 1e-12);
isoRaw_vw = vRMS_map_raw ./ max(wRMS_map_raw, 1e-12);
isoPod_uw = uRMS_map_pod ./ max(wRMS_map_pod, 1e-12);
isoPod_vw = vRMS_map_pod ./ max(wRMS_map_pod, 1e-12);
isoVae_uw = uRMS_map_vae ./ max(wRMS_map_vae, 1e-12);
isoVae_vw = vRMS_map_vae ./ max(wRMS_map_vae, 1e-12);

fprintf("Statistics pass complete (%d snapshots).\n", nStats);

%% -------------------- Figure 5: Homogeneity / isotropy check --------------------
nLevStat = 60;
tList3 = {'Raw', sprintf('POD r=%d', rBest), 'VAE'};

figure('Name','Homogeneity/isotropy check — Raw vs POD vs beta-VAE','Color','w');
tiledlayout(3, 5, "Padding","compact","TileSpacing","compact");

maps = {uRMS_map_raw, vRMS_map_raw, wRMS_map_raw, isoRaw_uw, isoRaw_vw; ...
        uRMS_map_pod, vRMS_map_pod, wRMS_map_pod, isoPod_uw, isoPod_vw; ...
        uRMS_map_vae, vRMS_map_vae, wRMS_map_vae, isoVae_uw, isoVae_vw};
colTitles = {"u'_{rms}", "v'_{rms}", "w'_{rms}", "u'/w' (ideal=1)", "v'/w' (ideal=1)"};

for row = 1:3
    for col = 1:5
        nexttile;
        contourf(Xg, Zg, maps{row,col}, nLevStat, 'LineColor','none'); colorbar;
        axis equal tight; xlabel('x'); ylabel('z');
        title(sprintf('%s  %s', tList3{row}, colTitles{col}));
    end
end

sgtitle('Homogeneity/isotropy check — BOX turbulence');

%% -------------------- Figure 6: RMS vs time --------------------
tIdx = (1:nStats)';

figure('Name','RMS vs time — Raw vs POD vs beta-VAE','Color','w');
tiledlayout(1, 3, "Padding","compact","TileSpacing","compact");

nexttile;
plot(tIdx, uRMS_t_raw, '-', 'LineWidth',1.5); hold on;
plot(tIdx, uRMS_t_pod, '--','LineWidth',1.5);
plot(tIdx, uRMS_t_vae, ':', 'LineWidth',1.5);
grid on; xlabel('Time index'); ylabel("u'_{rms}");
title("u' RMS vs time"); legend('Raw','POD','VAE','Location','best');

nexttile;
plot(tIdx, vRMS_t_raw, '-', 'LineWidth',1.5); hold on;
plot(tIdx, vRMS_t_pod, '--','LineWidth',1.5);
plot(tIdx, vRMS_t_vae, ':', 'LineWidth',1.5);
grid on; xlabel('Time index'); ylabel("v'_{rms}");
title("v' RMS vs time"); legend('Raw','POD','VAE','Location','best');

nexttile;
plot(tIdx, wRMS_t_raw, '-', 'LineWidth',1.5); hold on;
plot(tIdx, wRMS_t_pod, '--','LineWidth',1.5);
plot(tIdx, wRMS_t_vae, ':', 'LineWidth',1.5);
grid on; xlabel('Time index'); ylabel("w'_{rms}");
title("w' RMS vs time"); legend('Raw','POD','VAE','Location','best');

sgtitle('RMS stationarity check — BOX turbulence');

%% -------------------- Figure 7: Energy spectrum --------------------
valid   = kx_pos > 0;
k_valid = kx_pos(valid);
E_v     = E_raw(valid);

kRef_idx = max(1, round(numel(k_valid) / 4));
C_ref    = E_v(kRef_idx) * k_valid(kRef_idx)^(5/3);
E_ref    = C_ref * k_valid.^(-5/3);

figure('Name','Energy spectrum — Raw vs POD vs beta-VAE','Color','w');
loglog(k_valid, E_raw(valid), '-',  'LineWidth',1.8); hold on;
loglog(k_valid, E_pod(valid), '--', 'LineWidth',1.5);
loglog(k_valid, E_vae(valid), ':',  'LineWidth',1.5);
loglog(k_valid, E_ref,        'k--','LineWidth',1.0);
grid on; xlabel('k_x  (wavenumber)'); ylabel('E(k_x)');
title('1D energy spectrum (u+v+w) — BOX turbulence');
legend('Raw','POD','beta-VAE','k^{-5/3}','Location','best');

%% -------------------- Figure 8: PDF of u' --------------------
[nR_raw, eR] = histcounts(pdfBuf_raw, nBins, 'Normalization','pdf');
[nR_pod, eP] = histcounts(pdfBuf_pod, nBins, 'Normalization','pdf');
[nR_vae, eV] = histcounts(pdfBuf_vae, nBins, 'Normalization','pdf');

cR = 0.5*(eR(1:end-1)+eR(2:end));
cP = 0.5*(eP(1:end-1)+eP(2:end));
cV = 0.5*(eV(1:end-1)+eV(2:end));

u_std   = std(double(pdfBuf_raw));
u_gauss = exp(-0.5*(cR/u_std).^2) / (u_std*sqrt(2*pi));

figure('Name',"PDF of u' — Raw vs POD vs beta-VAE",'Color','w');
semilogy(cR, nR_raw, '-',  'LineWidth',1.5); hold on;
semilogy(cP, nR_pod, '--', 'LineWidth',1.5);
semilogy(cV, nR_vae, ':',  'LineWidth',1.5);
semilogy(cR, u_gauss, 'k--','LineWidth',1.2);
grid on; xlabel("u'"); ylabel('PDF');
title("PDF of u' fluctuations — BOX turbulence");
legend('Raw','POD','beta-VAE','Gaussian','Location','best');

%% ========================== FUNCTIONS ==========================

function Tensor = getBoxTensor(S)
% Build Tensor [3, Nz, Nx, Nt] = [u; v; w]
if isfield(S,'U') && isnumeric(S.U) && ndims(S.U)==4 && size(S.U,4)==3
    A = S.U;
    Tensor = zeros(3, size(A,2), size(A,3), size(A,1), 'like', A);
    Tensor(1,:,:,:) = permute(A(:,:,:,1), [4 2 3 1]);
    Tensor(2,:,:,:) = permute(A(:,:,:,2), [4 2 3 1]);
    Tensor(3,:,:,:) = permute(A(:,:,:,3), [4 2 3 1]);
    fprintf("Using S.U [Nt,Nz,Nx,3]: u=1, v=2, w=3.\n");
    return;
end
error(['Could not build 3-component Tensor.\n' ...
       'Expected S.U of size [Nt,Nz,Nx,3].']);
end

function [err_u, err_uvw] = computeErrVAE(enc, dec, DataN_all, DataFluc_all, ...
    muC, stdC, uMean, vMean, wMean, Nz, Nx, evalIdx)

SSE_u = 0; EN_u  = 0;
SSE_uvw = 0; EN_uvw = 0;

for ii = 1:numel(evalIdx)
    t = evalIdx(ii);

    Xt = dlarray(single(DataN_all(:,:,:,t)), "SSCB");
    try
        [mu, ~] = forward(enc, Xt);
    catch
        mu = forward(enc, Xt);
    end

    XrecN = forward(dec, mu);
    XrecN = centerCropSSCB(XrecN, Nz, Nx);
    XrecN = squeeze(gather(extractdata(XrecN)));

    uRec = XrecN(:,:,1)*stdC(1,1,1) + muC(1,1,1);
    vRec = XrecN(:,:,2)*stdC(1,1,2) + muC(1,1,2);
    wRec = XrecN(:,:,3)*stdC(1,1,3) + muC(1,1,3);

    uRecP = uRec - uMean;
    vRecP = vRec - vMean;
    wRecP = wRec - wMean;

    uTrueP = squeeze(DataFluc_all(:,:,1,t));
    vTrueP = squeeze(DataFluc_all(:,:,2,t));
    wTrueP = squeeze(DataFluc_all(:,:,3,t));

    du = uTrueP - uRecP;
    dv = vTrueP - vRecP;
    dw = wTrueP - wRecP;

    SSE_u   = SSE_u   + sum(du(:).^2);
    EN_u    = EN_u    + sum(uTrueP(:).^2);

    SSE_uvw = SSE_uvw + sum(du(:).^2) + sum(dv(:).^2) + sum(dw(:).^2);
    EN_uvw  = EN_uvw  + sum(uTrueP(:).^2) + sum(vTrueP(:).^2) + sum(wTrueP(:).^2);
end

err_u   = SSE_u   / max(EN_u,   1e-12);
err_uvw = SSE_uvw / max(EN_uvw, 1e-12);
end

function [err_u_r, err_uvw_r] = computeErrPOD(POD, Tensor, evalIdx)
Nz    = POD.Nz;
Nx    = POD.Nx;
ranks = POD.ranks(:);
Nt    = size(Tensor, 4);
Ndof  = 3 * Nz * Nx;

U = zeros(Ndof, Nt);
for t = 1:Nt
    u  = squeeze(Tensor(1,:,:,t));
    v  = squeeze(Tensor(2,:,:,t));
    w  = squeeze(Tensor(3,:,:,t));
    U(:,t) = [u(:); v(:); w(:)];
end

Umean = double(POD.Umean);
Uf    = U - Umean;

Phi = POD.Phi;
S   = POD.S;
V   = POD.V;

kEval = evalIdx(:);
kEval = kEval(kEval>=1 & kEval<=Nt);

err_u_r   = zeros(numel(ranks), 1);
err_uvw_r = zeros(numel(ranks), 1);

for i = 1:numel(ranks)
    r = min(ranks(i), size(Phi,2));

    SSE_u   = 0; EN_u   = 0;
    SSE_uvw = 0; EN_uvw = 0;

    for kk = 1:numel(kEval)
        k = kEval(kk);

        uf_t   = Uf(:,k);
        uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(k,1:r)');

        uTrueP = uf_t(1:Nz*Nx);
        vTrueP = uf_t(Nz*Nx+1:2*Nz*Nx);
        wTrueP = uf_t(2*Nz*Nx+1:end);

        uRecP  = uf_hat(1:Nz*Nx);
        vRecP  = uf_hat(Nz*Nx+1:2*Nz*Nx);
        wRecP  = uf_hat(2*Nz*Nx+1:end);

        du = uTrueP - uRecP;
        dv = vTrueP - vRecP;
        dw = wTrueP - wRecP;

        SSE_u   = SSE_u   + sum(du.^2);
        EN_u    = EN_u    + sum(uTrueP.^2);

        SSE_uvw = SSE_uvw + sum(du.^2) + sum(dv.^2) + sum(dw.^2);
        EN_uvw  = EN_uvw  + sum(uTrueP.^2) + sum(vTrueP.^2) + sum(wTrueP.^2);
    end

    err_u_r(i)   = SSE_u   / max(EN_u,   1e-12);
    err_uvw_r(i) = SSE_uvw / max(EN_uvw, 1e-12);
end
end

function [uRec, vRec, wRec, uTrue, vTrue, wTrue] = reconstructOneVAE( ...
    enc, dec, DataN_all, Data_all, muC, stdC, Nz, Nx, t)

Xt = dlarray(single(DataN_all(:,:,:,t)), "SSCB");
try
    [mu, ~] = forward(enc, Xt);
catch
    mu = forward(enc, Xt);
end

XrecN = forward(dec, mu);
XrecN = centerCropSSCB(XrecN, Nz, Nx);
XrecN = squeeze(gather(extractdata(XrecN)));

uRec = XrecN(:,:,1)*stdC(1,1,1) + muC(1,1,1);
vRec = XrecN(:,:,2)*stdC(1,1,2) + muC(1,1,2);
wRec = XrecN(:,:,3)*stdC(1,1,3) + muC(1,1,3);

uTrue = squeeze(Data_all(:,:,1,t));
vTrue = squeeze(Data_all(:,:,2,t));
wTrue = squeeze(Data_all(:,:,3,t));
end

function [uRec, vRec, wRec] = reconstructOneVAEQuiet(enc, dec, DataN_all, muC, stdC, Nz, Nx, t)

Xt = dlarray(single(DataN_all(:,:,:,t)), "SSCB");
try
    [mu, ~] = forward(enc, Xt);
catch
    mu = forward(enc, Xt);
end

XrecN = forward(dec, mu);
XrecN = centerCropSSCB(XrecN, Nz, Nx);
XrecN = squeeze(gather(extractdata(XrecN)));

uRec = double(XrecN(:,:,1)*stdC(1,1,1) + muC(1,1,1));
vRec = double(XrecN(:,:,2)*stdC(1,1,2) + muC(1,1,2));
wRec = double(XrecN(:,:,3)*stdC(1,1,3) + muC(1,1,3));
end

function [uRec, vRec, wRec] = reconstructOnePOD(POD, tPlot, r)
Nz    = POD.Nz;
Nx    = POD.Nx;
Phi   = POD.Phi;
S     = POD.S;
V     = POD.V;
Umean = double(POD.Umean);

r = min(r, size(Phi,2));

uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(tPlot,1:r)');
u_full = uf_hat + Umean;

uRec = reshape(u_full(1:Nz*Nx),               Nz, Nx);
vRec = reshape(u_full(Nz*Nx+1:2*Nz*Nx),       Nz, Nx);
wRec = reshape(u_full(2*Nz*Nx+1:end),          Nz, Nx);
end

function [Eu, Ev, Ew] = addSpec(uF, vF, wF, Nfft, Nk, Eu, Ev, Ew)
Fu = fft(uF, Nfft, 2) / Nfft;
Fv = fft(vF, Nfft, 2) / Nfft;
Fw = fft(wF, Nfft, 2) / Nfft;

Pu = abs(Fu(:,1:Nk)).^2;
Pv = abs(Fv(:,1:Nk)).^2;
Pw = abs(Fw(:,1:Nk)).^2;

Pu(:,2:end-1) = 2*Pu(:,2:end-1);
Pv(:,2:end-1) = 2*Pv(:,2:end-1);
Pw(:,2:end-1) = 2*Pw(:,2:end-1);

Eu = Eu + mean(Pu,1).';
Ev = Ev + mean(Pv,1).';
Ew = Ew + mean(Pw,1).';
end

function Xc = centerCropSSCB(X, Nz, Nx)
sz = size(X);
H  = sz(1);
W  = sz(2);

if H == Nz && W == Nx
    Xc = X;
    return;
end

r0 = floor((H - Nz)/2) + 1;
c0 = floor((W - Nx)/2) + 1;
r1 = r0 + Nz - 1;
c1 = c0 + Nx - 1;

r0 = max(1, r0); c0 = max(1, c0);
r1 = min(H, r1); c1 = min(W, c1);

Xc = X(r0:r1, c0:c1, :, :);

sz2 = size(Xc);
if sz2(1) ~= Nz || sz2(2) ~= Nx
    Xc = Xc(1:min(Nz,sz2(1)), 1:min(Nx,sz2(2)), :, :);
end
end

function cmap = redblue(n)
if nargin < 1, n = 256; end
m = floor(n/2);
r = [linspace(0,1,m)'; ones(n-m,1)];
g = [linspace(0,1,m)'; linspace(1,0,n-m)'];
b = [ones(m,1);        linspace(1,0,n-m)'];
cmap = [r g b];
end
