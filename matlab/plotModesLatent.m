%% ============================================================
% Plots for POD and beta-VAE modes + spectrum comparison
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% -------------------- USER CHOICES --------------------
vaeFile  = 'bestModel_betaVAE_TensorRe100_500x500_Nt500_lat3_beta5em04_bs32_ep300_lr3em04.mat';
vaeFile2    = 'bestModel_betaVAE_TensorRe100_500x500_Nt500_lat3_beta5em04_bs32_ep300_lr3em04.mat';     % second beta-VAE model (different latent dim); used only in Fig 4
useVae2     = false; % set to true to include second model in Fig 4
podFile  = 'resultsPOD.mat';
dataFile = '';   % '' -> use VAE's saved inFile

% Fig 3 (correlation matrices): how many top POD modes to include.
% Set to [] to use the same number of modes as the beta-VAE latent dim.
nPODcorr = [];

% Channel selection: if the data file has more channels than the VAE was
% trained on, pick which ones to use. Examples:
%   []     -> use first expectedC channels (works for cylinder, box, channelEdge)
%   [1 3]  -> u and w from a [Nt,Nz,Nx,3] file (channel x-z case)
chanSel = [];

compNames    = {'u','v'};   % labels for the two components shown
nModesPlot   = 6;           % how many modes per figure
useDeltaMode = true;        % beta-VAE mode
nLevels      = 30;          % colormap levels

%% -------------------- LOCATE FILES --------------------
currentFile      = mfilename('fullpath');
codeFolder       = fileparts(currentFile);
root2Up          = fileparts(fileparts(codeFolder));
bestModelsFolder = fullfile(root2Up, 'ROM_TurbulentFlows_bestModels');

if ~isfile(vaeFile),  vaeFile = fullfile(bestModelsFolder, vaeFile); end
if ~isfile(podFile),  podFile = fullfile(bestModelsFolder, podFile); end

assert(isfile(vaeFile), 'VAE file not found: %s', vaeFile);
assert(isfile(podFile), 'POD file not found: %s', podFile);

hasVae2 = useVae2 && ~isempty(vaeFile2);
if hasVae2
    if ~isfile(vaeFile2), vaeFile2 = fullfile(bestModelsFolder, vaeFile2); end
    assert(isfile(vaeFile2), 'VAE file 2 not found: %s', vaeFile2);
end

fprintf('VAE model : %s\n', vaeFile);
fprintf('POD file  : %s\n', podFile);
if hasVae2, fprintf('VAE model2: %s\n', vaeFile2); end

%% -------------------- LOAD VAE MODEL --------------------
Sv = load(vaeFile);

if isfield(Sv,'bestEnc'); enc = Sv.bestEnc; elseif isfield(Sv,'enc'); enc = Sv.enc; else; error('encoder not found'); end
if isfield(Sv,'bestDec'); dec = Sv.bestDec; elseif isfield(Sv,'dec'); dec = Sv.dec; else; error('decoder not found'); end

assert(isfield(Sv,'muC') && isfield(Sv,'stdC'), 'muC/stdC missing in VAE file');
muC  = Sv.muC;
stdC = Sv.stdC;

if isfield(Sv,'latentDim'); latentDim = double(Sv.latentDim); else; error('latentDim missing in VAE file'); end
if isfield(Sv,'beta'); betaVal = double(Sv.beta); else; betaVal = NaN; end

if isempty(dataFile)
    if isfield(Sv,'inFile') && ~isempty(Sv.inFile)
        dataFile = char(Sv.inFile);
    else
        error('dataFile is empty and VAE file has no inFile field. Set dataFile manually.');
    end
end
assert(isfile(dataFile), 'dataFile not found: %s', dataFile);
fprintf('Data file : %s\n', dataFile);
fprintf('VAE: latentDim = %d , beta = %.4g\n', latentDim, betaVal);

%% -------------------- LOAD VAE MODEL 2 (Fig 4 only) --------------------
if hasVae2
    Sv2 = load(vaeFile2);
    if isfield(Sv2,'bestEnc'); enc2 = Sv2.bestEnc; elseif isfield(Sv2,'enc'); enc2 = Sv2.enc; else; error('encoder not found in VAE2'); end
    if isfield(Sv2,'bestDec'); dec2 = Sv2.bestDec; elseif isfield(Sv2,'dec'); dec2 = Sv2.dec; else; error('decoder not found in VAE2'); end
    assert(isfield(Sv2,'muC') && isfield(Sv2,'stdC'), 'muC/stdC missing in VAE2 file');
    muC2  = Sv2.muC;
    stdC2 = Sv2.stdC;
    if isfield(Sv2,'latentDim'); latentDim2 = double(Sv2.latentDim); else; error('latentDim missing in VAE2'); end
    if isfield(Sv2,'beta'); betaVal2 = double(Sv2.beta); else; betaVal2 = NaN; end
    fprintf('VAE2: latentDim = %d , beta = %.4g\n', latentDim2, betaVal2);
end

nModesPlot = min(5, latentDim);

%% -------------------- LOAD DATA TENSOR --------------------
% Auto-detect layout:
%   - Tensor [C, N1, N2, Nt]            -> cylinder convention
%   - U  [Nt, N1, N2, 3] or UW [..,2]   -> channel / box convention
[Tensor, xAxis, yAxis, times] = loadTensorAuto(dataFile);

% Reconcile data channels with the VAE's expected channels (size of muC).
expectedC = size(muC, 3);
Cdata     = size(Tensor, 1);

if isempty(chanSel)
    if expectedC > Cdata
        error('VAE expects %d channels but data has only %d.', expectedC, Cdata);
    end
    chanSel = 1:expectedC;
else
    assert(numel(chanSel) == expectedC, ...
        'chanSel has %d entries but VAE expects %d channels.', numel(chanSel), expectedC);
    assert(all(chanSel >= 1 & chanSel <= Cdata), ...
        'chanSel indices must be within 1..%d (data has %d channels).', Cdata, Cdata);
end

if ~isequal(chanSel(:).', 1:Cdata)
    fprintf('Selecting channels %s of %d data channels (VAE expects %d).\n', ...
        mat2str(chanSel), Cdata, expectedC);
    Tensor = Tensor(chanSel, :, :, :);
end

C  = size(Tensor,1);
N1 = size(Tensor,2);
N2 = size(Tensor,3);
Nt = size(Tensor,4);
fprintf('Tensor: [C=%d, N1=%d, N2=%d, Nt=%d]\n', C, N1, N2, Nt);

% [N1, N2, C, Nt] (SSCB)
Data = permute(Tensor, [2 3 1 4]);

% Normalize for encoder
DataN = Data;
for c = 1:C
    DataN(:,:,c,:) = (Data(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
end

%% -------------------- LOAD POD --------------------
Sp = load(podFile);
if     isfield(Sp,'POD'),            POD = Sp.POD;
elseif isfield(Sp,'resultsPOD'),     POD = Sp.resultsPOD;
elseif isfield(Sp,'resultsPOD_box'), POD = Sp.resultsPOD_box;
else
    f = fieldnames(Sp); POD = Sp.(f{1});
end

Phi   = POD.Phi;
Ssvd  = POD.S;
Vsvd  = POD.V;
sing  = diag(Ssvd);

fprintf('POD : %d modes available\n', size(Phi,2));

%% -------------------- POD MODES + a_i(t) --------------------
nPOD = min(nModesPlot, size(Phi,2));

phi_pod_c1 = zeros(N1, N2, nPOD);
phi_pod_c2 = zeros(N1, N2, nPOD);
for i = 1:nPOD
    [phi_pod_c1(:,:,i), phi_pod_c2(:,:,i)] = splitComponents(Phi(:,i), N1, N2);
end

aPOD = zeros(Nt, nPOD);
for i = 1:nPOD
    aPOD(:,i) = sing(i) * Vsvd(:,i);
end

[fsPOD, ~] = inferSampling(times, Nt);

%% -------------------- VAE MODES + r_i(t) --------------------
% Encode all snapshots
fprintf('Encoding all %d snapshots ...\n', Nt);
Rmu = zeros(latentDim, Nt, 'single');
for t = 1:Nt
    Xt = dlarray(single(DataN(:,:,:,t)), 'SSCB');
    [muT, ~] = forward(enc, Xt);
    Rmu(:, t) = gather(extractdata(muT));
end

% Energy ranking: variance of r_i(t) across time
latentVar     = var(double(Rmu), 0, 2);
latentStd     = sqrt(latentVar);
[~, latentOrder] = sort(latentVar, 'descend');

% Top latent dims for mode plot
keepIdx = latentOrder(1:nModesPlot);
rTop    = double(Rmu(keepIdx, :)).';   % [Nt, nModesPlot]

% Baseline D(0)
z0  = dlarray(zeros(latentDim, 1, 'single'), 'CB');
Xz0 = forward(dec, z0);
Xz0 = centerCropSSCB(Xz0, N1, N2);
Xz0 = squeeze(gather(extractdata(Xz0)));

phi_vae_c1 = zeros(N1, N2, nModesPlot);
phi_vae_c2 = zeros(N1, N2, nModesPlot);

for k = 1:nModesPlot
    i = keepIdx(k);
    e = zeros(latentDim, 1, 'single'); e(i) = 1;
    Ze = dlarray(e, 'CB');
    Xe = forward(dec, Ze);
    Xe = centerCropSSCB(Xe, N1, N2);
    Xe = squeeze(gather(extractdata(Xe)));

    if useDeltaMode, modeNorm = Xe - Xz0; else, modeNorm = Xe; end

    % Denormalize (no mean added: this is a pattern, not a field)
    modePhys = modeNorm;
    for c = 1:C
        modePhys(:,:,c) = modeNorm(:,:,c) .* stdC(1,1,c);
    end

    phi_vae_c1(:,:,k) = modePhys(:,:,1);
    if C >= 2
        phi_vae_c2(:,:,k) = modePhys(:,:,2);
    end
end

[fsVAE, ~] = inferSampling(times, Nt);

%% =========================================================
%  FIGURE 1: POD spatial modes
%% =========================================================
figure('Name','POD Modes','Color','w','Position',[50 50 1400 900]);
tl = tiledlayout(nPOD, 3, 'Padding','compact','TileSpacing','compact');
title(tl, 'POD spatial modes');

for i = 1:nPOD
    nexttile(tl);
    plotMode2D(xAxis, yAxis, phi_pod_c1(:,:,i));
    ylabel(sprintf('Mode %d', i));
    if i == 1, title(compNames{1}); end

    nexttile(tl);
    plotMode2D(xAxis, yAxis, phi_pod_c2(:,:,i));
    if i == 1, title(compNames{2}); end

    nexttile(tl);
    plotSpectrum(aPOD(:,i), fsPOD);
    if i == 1, title('|FFT(a_i(t))|'); end
end

%% =========================================================
%  FIGURE 2: beta-VAE modes
%% =========================================================
figure('Name','beta-VAE Modes','Color','w','Position',[80 80 1400 900]);
tl = tiledlayout(nModesPlot, 3, 'Padding','compact','TileSpacing','compact');
if useDeltaMode
    title(tl, 'beta-VAE modes  phi_i = D(e_i) - D(0)');
else
    title(tl, 'beta-VAE modes  phi_i = D(e_i)');
end

for k = 1:nModesPlot
    iLat = keepIdx(k);

    nexttile(tl);
    plotMode2D(xAxis, yAxis, phi_vae_c1(:,:,k));
    ylabel(sprintf('Mode %d  (z_{%d})', k, iLat));
    if k == 1, title(compNames{1}); end

    nexttile(tl);
    plotMode2D(xAxis, yAxis, phi_vae_c2(:,:,k));
    if k == 1, title(compNames{2}); end

    nexttile(tl);
    plotSpectrum(rTop(:,k), fsVAE);
    if k == 1, title('|FFT(r_i(t))|'); end
end

%% =========================================================
%  FIGURE 3: correlation matrices
%% =========================================================
R_vae    = double(Rmu(latentOrder, :)).';     % [Nt, latentDim]
Cvae     = abs(corr(R_vae));
detVae   = det(Cvae);

if isempty(nPODcorr), nPODcorr = latentDim; end
nPODcorr = min(nPODcorr, size(Vsvd,2));
Apod     = Vsvd(:, 1:nPODcorr) * diag(sing(1:nPODcorr));   % [Nt, nPODcorr]
Cpod     = abs(corr(Apod));
detPod   = det(Cpod);

figure('Name','|R| Correlation: beta-VAE vs POD','Color','w','Position',[120 120 1100 480]);
tl = tiledlayout(1, 2, 'Padding','compact','TileSpacing','compact');
nexttile(tl);
plotCorrMatrix(Cvae, sprintf('\\beta-VAE \\beta=%.3g', ...
    betaVal));

nexttile(tl);
plotCorrMatrix(Cpod, 'POD');

%% =========================================================
%  FIGURE 4: Normalized error vs number of modes
%% =========================================================

% --- POD: read stored rank errors from the results struct ---
% Priority: multi-component Ek (uv / uw / uvw) > single-component (u)
if isfield(POD,'ranks')
    pod_ranks = double(POD.ranks(:)');
    if     isfield(POD,'Ek_uv_ranks'),  Ek_pod = double(POD.Ek_uv_ranks(:)');
    elseif isfield(POD,'Ek_uw_ranks'),  Ek_pod = double(POD.Ek_uw_ranks(:)');
    elseif isfield(POD,'Ek_uvw_ranks'), Ek_pod = double(POD.Ek_uvw_ranks(:)');
    elseif isfield(POD,'Ek_u_ranks'),   Ek_pod = double(POD.Ek_u_ranks(:)');
    else
        error('POD struct has ranks but no Ek_XX_ranks field.');
    end
    err_pod_pct = 100 - Ek_pod;   % normalized error (%)
else
    error('POD struct has no ranks field. Run the POD script first.');
end

% --- VAE: normalized error with top-k latent dims active, rest masked to 0 ---
fprintf('Computing VAE error vs latent dims ...\n');
if isfield(Sv,'trIdx') && isfield(Sv,'valIdx')
    trIdx = Sv.trIdx(:)';
    vaIdx = Sv.valIdx(:)';
else
    trIdx = 1:Nt;  vaIdx = [];
end
EN_tr = computeERR_denom(DataN, stdC, C, trIdx);
if ~isempty(vaIdx), EN_va = computeERR_denom(DataN, stdC, C, vaIdx); end

err_vae_tr = zeros(1, latentDim);
err_vae_va = zeros(1, latentDim);
for k = 1:latentDim
    Rmu_k = zeros(size(Rmu), 'single');
    Rmu_k(latentOrder(1:k), :) = Rmu(latentOrder(1:k), :);
    err_vae_tr(k) = computeSSE_batch(dec, Rmu_k, DataN, stdC, C, trIdx, N1, N2, 32) / EN_tr;
    if ~isempty(vaIdx)
        err_vae_va(k) = computeSSE_batch(dec, Rmu_k, DataN, stdC, C, vaIdx, N1, N2, 32) / EN_va;
    end
    fprintf('  k = %d / %d\n', k, latentDim);
end

% --- VAE 2: normalize with model-2 stats, encode, compute error ---
if hasVae2
    fprintf('Encoding all %d snapshots with VAE2 ...\n', Nt);
    DataN2 = Data;
    for c = 1:C
        DataN2(:,:,c,:) = (Data(:,:,c,:) - muC2(1,1,c)) ./ stdC2(1,1,c);
    end
    if isfield(Sv2,'trIdx') && isfield(Sv2,'valIdx')
        trIdx2 = Sv2.trIdx(:)'; vaIdx2 = Sv2.valIdx(:)';
    else
        trIdx2 = 1:Nt; vaIdx2 = [];
    end
    Rmu2 = zeros(latentDim2, Nt, 'single');
    for t = 1:Nt
        Xt2 = dlarray(single(DataN2(:,:,:,t)), 'SSCB');
        [muT2, ~] = forward(enc2, Xt2);
        Rmu2(:, t) = gather(extractdata(muT2));
    end
    latentVar2 = var(double(Rmu2), 0, 2);
    [~, latentOrder2] = sort(latentVar2, 'descend');
    fprintf('Computing VAE2 error vs latent dims ...\n');
    EN_tr2 = computeERR_denom(DataN2, stdC2, C, trIdx2);
    if ~isempty(vaIdx2), EN_va2 = computeERR_denom(DataN2, stdC2, C, vaIdx2); end
    err_vae2_tr = zeros(1, latentDim2);
    err_vae2_va = zeros(1, latentDim2);
    for k = 1:latentDim2
        Rmu2_k = zeros(size(Rmu2), 'single');
        Rmu2_k(latentOrder2(1:k), :) = Rmu2(latentOrder2(1:k), :);
        err_vae2_tr(k) = computeSSE_batch(dec2, Rmu2_k, DataN2, stdC2, C, trIdx2, N1, N2, 32) / EN_tr2;
        if ~isempty(vaIdx2)
            err_vae2_va(k) = computeSSE_batch(dec2, Rmu2_k, DataN2, stdC2, C, vaIdx2, N1, N2, 32) / EN_va2;
        end
        fprintf('  VAE2 k = %d / %d\n', k, latentDim2);
    end
end

figure('Name','Normalized Error vs Modes','Color','w','Position',[150 150 900 600]);
tl  = tiledlayout(1, 1, 'Padding','compact','TileSpacing','compact');
title(tl, 'Normalized reconstruction error vs number of modes');

ax4 = nexttile(tl);
hold(ax4, 'on');
plot(ax4, pod_ranks, err_pod_pct, 'o-', 'LineWidth', 1.5,'DisplayName', 'POD');
plot(ax4, 1:latentDim, err_vae_tr*100, '-', 'LineWidth', 1.5, ...
    'DisplayName', sprintf('\\beta-VAE d=%d (train)', latentDim));
if ~isempty(vaIdx)
    plot(ax4, 1:latentDim, err_vae_va*100, '--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('\\beta-VAE d=%d (val)', latentDim));
end
if hasVae2
    plot(ax4, 1:latentDim2, err_vae2_tr*100, '-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('\\beta-VAE d=%d (train)', latentDim2));
    if ~isempty(vaIdx2)
        plot(ax4, 1:latentDim2, err_vae2_va*100, '--', 'LineWidth', 1.5, ...
            'DisplayName', sprintf('\\beta-VAE d=%d (val)', latentDim2));
    end
end
hold(ax4, 'off');
xlabel(ax4, 'Number of modes considered');
ylabel(ax4, 'Normalized error (%)');
legend(ax4, 'Location', 'best');
grid(ax4, 'on');
xmax = max(pod_ranks(end), latentDim);
if hasVae2, xmax = max(xmax, latentDim2); end
xlim(ax4, [0, xmax + 1]);

%% =========================================================
%  FIGURE 5: Captured energy vs number of modes
%% =========================================================
figure('Name','Captured Energy vs Modes','Color','w','Position',[170 170 900 600]);
tl  = tiledlayout(1, 1, 'Padding','compact','TileSpacing','compact');
title(tl, 'Captured energy vs number of modes');

ax5 = nexttile(tl);
hold(ax5, 'on');
plot(ax5, pod_ranks, Ek_pod, 'o-', 'LineWidth', 1.5, 'DisplayName', 'POD');
plot(ax5, 1:latentDim, (1 - err_vae_tr)*100, '-', 'LineWidth', 1.5, ...
    'DisplayName', sprintf('\\beta-VAE d=%d (train)', latentDim));
if ~isempty(vaIdx)
    plot(ax5, 1:latentDim, (1 - err_vae_va)*100, '--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('\\beta-VAE d=%d (val)', latentDim));
end
if hasVae2
    plot(ax5, 1:latentDim2, (1 - err_vae2_tr)*100, '-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('\\beta-VAE d=%d (train)', latentDim2));
    if ~isempty(vaIdx2)
        plot(ax5, 1:latentDim2, (1 - err_vae2_va)*100, '--', 'LineWidth', 1.5, ...
            'DisplayName', sprintf('\\beta-VAE d=%d (val)', latentDim2));
    end
end
hold(ax5, 'off');
xlabel(ax5, 'Number of modes considered');
ylabel(ax5, 'Captured energy (%)');
legend(ax5, 'Location', 'best');
grid(ax5, 'on');
xlim(ax5, [0, xmax + 1]);
ylim(ax5, [0, 100]);

%% ========================== HELPER FUNCTIONS ==========================

function [Tensor, xAxis, yAxis, times] = loadTensorAuto(dataFile)
% Returns Tensor[C, N1, N2, Nt] and 1-D coord vectors when available.

S = load(dataFile);

if isfield(S,'Tensor')
    % Cylinder convention: Tensor [C, N1, N2, Nt]
    Tensor = S.Tensor;
    folder = fileparts(dataFile);
    xAxis = []; yAxis = [];
    if isfile(fullfile(folder,'X.mat'))
        SX = load(fullfile(folder,'X.mat')); fnx = fieldnames(SX);
        Xg = SX.(fnx{1}); xAxis = Xg(1,:);
    end
    if isfile(fullfile(folder,'Y.mat'))
        SY = load(fullfile(folder,'Y.mat')); fny = fieldnames(SY);
        Yg = SY.(fny{1}); yAxis = Yg(:,1).';
    end
    if isempty(xAxis), xAxis = 1:size(Tensor,3); end
    if isempty(yAxis), yAxis = 1:size(Tensor,2); end
    times = 1:size(Tensor,4);
    return;
end

% Channel / box convention
if isfield(S,'U') && size(S.U,4) >= 2
    V = S.U;
elseif isfield(S,'UW')
    V = S.UW;
else
    error('Could not find Tensor / U / UW in %s', dataFile);
end

Nt = size(V,1); Nz = size(V,2); Nx = size(V,3); C = size(V,4);
Tensor = zeros(C, Nz, Nx, Nt, 'single');
for c = 1:C
    Tensor(c,:,:,:) = permute(single(V(:,:,:,c)), [4 2 3 1]);
end

if isfield(S,'x_points'), xAxis = S.x_points(:)'; else, xAxis = 1:Nx; end
if isfield(S,'z_points'), yAxis = S.z_points(:)'; else, yAxis = 1:Nz; end
if isfield(S,'times'),    times = S.times(:)';    else, times = 1:Nt; end
end

% --------------------------------------------------------------------

function [c1, c2] = splitComponents(phi, N1, N2)
n = N1*N2;
c1 = reshape(phi(1:n), N1, N2);
if numel(phi) >= 2*n
    c2 = reshape(phi(n+1:2*n), N1, N2);
else
    c2 = zeros(N1, N2);
end
end

% --------------------------------------------------------------------

function plotMode2D(~, ~, F)
% Plot the spatial mode in pixel coords.
imagesc(F);
axis xy; axis tight;
mx = max(abs(F(:))); if mx<=0, mx = 1; end
clim([-mx mx]);
colormap(gca, redblue);
colorbar;
end

% --------------------------------------------------------------------

function plotSpectrum(sig, fs)
sig = sig(:) - mean(sig);
N = numel(sig);
F = fft(sig);
P = abs(F(1:floor(N/2)+1)) / N;
P(2:end-1) = 2 * P(2:end-1);
f = (0:floor(N/2))' * (fs/N);
semilogy(f(2:end), max(P(2:end),1e-12), 'LineWidth', 1.2);
xlabel('frequency'); ylabel('|FFT|'); grid on;
xlim([f(2) max(f)]);
end

% --------------------------------------------------------------------

function [fs, dt] = inferSampling(times, Nt)
if numel(times) == Nt && all(isfinite(times))
    dts = diff(times(:));
    if all(abs(dts - dts(1)) < 1e-9*max(1,abs(dts(1))))
        dt = dts(1);
    else
        dt = median(dts);
    end
    if dt <= 0, dt = 1; end
else
    dt = 1;
end
fs = 1/dt;
end

% --------------------------------------------------------------------

function Xc = centerCropSSCB(X, Nx, Ny)
sz = size(X); H = sz(1); W = sz(2);
if H == Nx && W == Ny, Xc = X; return; end
r0 = floor((H - Nx)/2) + 1;
c0 = floor((W - Ny)/2) + 1;
r1 = r0 + Nx - 1;
c1 = c0 + Ny - 1;
r0 = max(1, r0); c0 = max(1, c0);
r1 = min(H, r1); c1 = min(W, c1);
Xc = X(r0:r1, c0:c1, :, :);
sz2 = size(Xc);
if sz2(1) ~= Nx || sz2(2) ~= Ny
    Xc = Xc(1:min(Nx,sz2(1)), 1:min(Ny,sz2(2)), :, :);
end
end

% --------------------------------------------------------------------

function plotCorrMatrix(Cmat, ttl)
imagesc(Cmat); axis image; colorbar; clim([0 1]);
title(ttl);
end

% --------------------------------------------------------------------

function cmap = redblue(n)
if nargin < 1, n = 256; end
m = floor(n/2);
r = [linspace(0,1,m)'; ones(n-m,1)];
g = [linspace(0,1,m)'; linspace(1,0,n-m)'];
b = [ones(m,1);        linspace(1,0,n-m)'];
cmap = [r g b];
end

% --------------------------------------------------------------------

function EN = computeERR_denom(DataN, stdC, C, idxSet)
% Sum of squared fluctuations (physical space) over all channels and snapshots in idxSet.
EN = 0;
for c = 1:C
    Dc = DataN(:,:,c,idxSet);
    EN = EN + sum(Dc(:).^2) * double(stdC(1,1,c))^2;
end
end

% --------------------------------------------------------------------

function SSE = computeSSE_batch(dec, Rmu_k, DataN, stdC, C, idxSet, N1, N2, bsz)
% Sum of squared reconstruction errors (physical space) in mini-batches.
SSE = 0;
n   = numel(idxSet);
for b = 1:bsz:n
    bidx = idxSet(b : min(b+bsz-1, n));
    Z    = dlarray(Rmu_k(:, bidx), 'CB');
    Xhat = forward(dec, Z);
    Xhat = centerCropSSCB(Xhat, N1, N2);
    Xhat = gather(extractdata(Xhat));   % [N1, N2, C, batch]
    for c = 1:C
        diff = DataN(:,:,c,bidx) - Xhat(:,:,c,:);
        SSE  = SSE + sum(diff(:).^2) * double(stdC(1,1,c))^2;
    end
end
end
