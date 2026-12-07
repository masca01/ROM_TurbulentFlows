%% ============================================================
% Compare POD vs beta-VAE using saved results (CHANNEL FLOW)
%
% Figure 1: Ek vs POD rank + VAE horizontal line
% Figure 2: ERR (SSE/EN) vs POD rank + VAE horizontal line
% Figure 3: Fields at tPlot (ONLY): TRUE | POD | beta-VAE  (u row, w row)
% Figure 4: Error maps at tPlot: VAE err and POD err (u and w)
%
% Case:
% channel_256x256_y0.0000_Nt4000_UVW.mat
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% -------------------- USER: file names --------------------
podFile = "resultsPOD_channel.mat";          % contains struct POD or resultsPOD
vaeFile = "bestModel_betaVAE_channel.mat";   % contains bestEnc/bestDec (or enc/dec) + muC/stdC

% Data location
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

dataFile = fullfile(dataFolder, 'CHANNEL_Turbulence', ...
    'channel_256x256_y0.0000_Nt4000_UVW.mat');

%% -------------------- Load POD results --------------------
Sp = load(podFile);

if isfield(Sp,"POD")
    POD = Sp.POD;
elseif isfield(Sp,"resultsPOD")
    POD = Sp.resultsPOD;
elseif isfield(Sp,"resultsPOD_channel")
    POD = Sp.resultsPOD_channel;
else
    error("Could not find POD struct in %s. Found: %s", ...
        podFile, strjoin(fieldnames(Sp), ", "));
end

fprintf("Loaded POD results: %s\n", podFile);

Nx = POD.Nx;
Nz = POD.Nz;
ranks    = POD.ranks(:);
EkPOD_u  = POD.Ek_u_ranks(:);
EkPOD_uw = POD.Ek_uw_ranks(:);

%% -------------------- Load beta-VAE best model --------------------
Sv = load(vaeFile);

% Networks
if isfield(Sv,"bestEnc")
    enc = Sv.bestEnc;
elseif isfield(Sv,"enc")
    enc = Sv.enc;
else
    error("Encoder not found in %s.", vaeFile);
end

if isfield(Sv,"bestDec")
    dec = Sv.bestDec;
elseif isfield(Sv,"dec")
    dec = Sv.dec;
else
    error("Decoder not found in %s.", vaeFile);
end

% Normalization
assert(isfield(Sv,"muC") && isfield(Sv,"stdC"), ...
    "muC/stdC not found in %s.", vaeFile);

muC  = Sv.muC;
stdC = Sv.stdC;

% Sizes
NxV = Nx; NzV = Nz;
if isfield(Sv,"Nx"), NxV = Sv.Nx; end
if isfield(Sv,"Nz"), NzV = Sv.Nz; end
if isfield(Sv,"Ny"), NzV = Sv.Ny; end   % in case your VAE saved Ny instead of Nz

assert(NxV==Nx && NzV==Nz, ...
    "VAE Nx,Nz (%d,%d) mismatch POD (%d,%d).", NxV,NzV,Nx,Nz);

latentDim = NaN; beta = NaN;
if isfield(Sv,"latentDim"), latentDim = Sv.latentDim; end
if isfield(Sv,"beta"), beta = Sv.beta; end

fprintf("Loaded beta-VAE model: %s\n", vaeFile);
if ~isnan(latentDim) && ~isnan(beta)
    fprintf("beta-VAE: latentDim=%d | beta=%.4g\n", latentDim, beta);
end

%% -------------------- Load dataset --------------------
Sd = load(dataFile);
Tensor = getChannelTensor(Sd);

C   = size(Tensor,1);
NxD = size(Tensor,2);
NzD = size(Tensor,3);
Nt  = size(Tensor,4);

assert(C==2, "Expected Tensor with C=2 (u,w).");
assert(NxD==Nx && NzD==Nz, ...
    "Tensor size mismatch with POD/VAE. Tensor=(%d,%d), POD/VAE=(%d,%d)", ...
    NxD,NzD,Nx,Nz);

fprintf("Loaded dataset: %s\n", dataFile);
fprintf("Tensor size = [%d, %d, %d, %d]\n", C, NxD, NzD, Nt);

% Data as [Nx,Nz,2,Nt]
Data = permute(Tensor, [2 3 1 4]);

% Mean fields for fluctuations
uMean = mean(Data(:,:,1,:), 4);
wMean = mean(Data(:,:,2,:), 4);

DataFluc = Data;
DataFluc(:,:,1,:) = Data(:,:,1,:) - uMean;
DataFluc(:,:,2,:) = Data(:,:,2,:) - wMean;

% Normalize using VAE muC/stdC
DataN = Data;
for c = 1:2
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
[errVAE_u, errVAE_uw] = computeErrVAE(enc, dec, DataN, DataFluc, ...
    muC, stdC, uMean, wMean, Nx, Nz, evalIdx);

EkVAE_u  = (1 - errVAE_u)  * 100;
EkVAE_uw = (1 - errVAE_uw) * 100;

fprintf("\n=== beta-VAE metrics on eval set ===\n");
fprintf("Ek_u   = %.2f%%\n", EkVAE_u);
fprintf("Ek_uw  = %.2f%%\n", EkVAE_uw);
fprintf("err_u  = %.6f  (SSE/EN)\n", errVAE_u);
fprintf("err_uw = %.6f  (SSE/EN)\n\n", errVAE_uw);

%% -------------------- POD: ERR vs rank on SAME evalIdx --------------------
[errPOD_u_r, errPOD_uw_r] = computeErrPOD(POD, Tensor, evalIdx);

%% -------------------- Figure 1: Ek vs POD rank + VAE lines --------------------
figure('Name','Ek comparison: POD vs beta-VAE','Color','w');
plot(ranks, EkPOD_u,  'o-', 'LineWidth', 1.5); hold on;
plot(ranks, EkPOD_uw, 's-', 'LineWidth', 1.5);
yline(EkVAE_u,  '--', sprintf('beta-VAE Ek_u = %.2f%%', EkVAE_u),   'LineWidth', 1.5);
yline(EkVAE_uw, '--', sprintf('beta-VAE Ek_{uw} = %.2f%%', EkVAE_uw), 'LineWidth', 1.5);
grid on; xlabel('POD rank r'); ylabel('E_k (%)');
title('Energy reconstruction comparison (fluctuations)');
legend('POD Ek_u','POD Ek_{uw}','Location','best');

%% -------------------- Figure 2: ERR vs POD rank + VAE lines --------------------
figure('Name','Error comparison: POD vs beta-VAE','Color','w');
plot(ranks, errPOD_u_r,  'o-', 'LineWidth', 1.5); hold on;
plot(ranks, errPOD_uw_r, 's-', 'LineWidth', 1.5);
yline(errVAE_u,  '--', sprintf('beta-VAE err_u = %.4f',  errVAE_u),  'LineWidth', 1.5);
yline(errVAE_uw, '--', sprintf('beta-VAE err_{uw} = %.4f', errVAE_uw), 'LineWidth', 1.5);
grid on; xlabel('POD rank r'); ylabel('Normalized reconstruction error (SSE/EN)');
title('Reconstruction error on fluctuations (lower is better)');
legend('POD err_u','POD err_{uw}','Location','best');

%% -------------------- tPlot and reconstructions --------------------
if isfield(POD,"tPlot")
    tPlot = POD.tPlot;
elseif isfield(POD,"kPlot")
    tPlot = POD.kPlot;
else
    tPlot = 1;
end
tPlot = max(1, min(Nt, tPlot));

% VAE recon (TOTAL physical)
[uRecVAE, wRecVAE, uTrue, wTrue] = reconstructOneVAE(enc, dec, DataN, Data, ...
    muC, stdC, Nx, Nz, tPlot);

% POD recon (TOTAL physical)
[~, bestI] = min(abs(EkPOD_u - EkVAE_u));
rBest = ranks(bestI);

[uRecPOD, wRecPOD] = reconstructOnePOD(POD, Tensor, tPlot, rBest);

%% -------------------- Figure 3: ONLY true + POD + VAE --------------------
clim_u = [min(uTrue(:)) max(uTrue(:))];
clim_w = [min(wTrue(:)) max(wTrue(:))];

figure('Name','Fields at tPlot: TRUE vs POD vs beta-VAE','Color','w');
tiledlayout(2,3,"Padding","compact","TileSpacing","compact");

% u row
nexttile; imagesc(uTrue);   axis image; colorbar; title(sprintf('u TRUE (t=%d)', tPlot)); clim(clim_u);
nexttile; imagesc(uRecPOD); axis image; colorbar; title(sprintf('u POD (r=%d)', rBest)); clim(clim_u);
nexttile; imagesc(uRecVAE); axis image; colorbar; title('u beta-VAE'); clim(clim_u);

% w row
nexttile; imagesc(wTrue);   axis image; colorbar; title('w TRUE'); clim(clim_w);
nexttile; imagesc(wRecPOD); axis image; colorbar; title(sprintf('w POD (r=%d)', rBest)); clim(clim_w);
nexttile; imagesc(wRecVAE); axis image; colorbar; title('w beta-VAE'); clim(clim_w);

sgtitle(sprintf('Channel snapshot t=%d | POD r=%d vs beta-VAE', tPlot, rBest));

%% -------------------- Figure 4: Error maps --------------------
uErrVAE = uRecVAE - uTrue;
wErrVAE = wRecVAE - wTrue;

uErrPOD = uRecPOD - uTrue;
wErrPOD = wRecPOD - wTrue;

figure('Name','Error maps at tPlot: beta-VAE vs POD','Color','w');
tiledlayout(2,2,"Padding","compact","TileSpacing","compact");

nexttile; imagesc(uErrVAE); axis image; colorbar; title('u VAE err');
nexttile; imagesc(uErrPOD); axis image; colorbar; title(sprintf('u POD err (r=%d)', rBest));

nexttile; imagesc(wErrVAE); axis image; colorbar; title('w VAE err');
nexttile; imagesc(wErrPOD); axis image; colorbar; title(sprintf('w POD err (r=%d)', rBest));

sgtitle(sprintf('Error maps at t=%d (TOTAL fields)', tPlot));

%% -------------------- Summary --------------------
fprintf("=== Summary ===\n");
fprintf("Using snapshot tPlot=%d\n", tPlot);
fprintf("Chosen POD rank for field compare: rBest=%d (closest Ek_u)\n", rBest);
fprintf("beta-VAE: Ek_u=%.2f%%, Ek_uw=%.2f%% | err_u=%.6f, err_uw=%.6f\n", ...
    EkVAE_u, EkVAE_uw, errVAE_u, errVAE_uw);

%% ========================== FUNCTIONS ==========================

function Tensor = getChannelTensor(S)
% Build Tensor [2,Nx,Nz,Nt] = [u; w]
% From file variable:
%   U : [Nt, Nx, Nz, 3]  -> components assumed [u,v,w]

if isfield(S,'U')
    A = S.U;

    % Expected case from your file:
    % A = [Nt, Nx, Nz, 3]
    if isnumeric(A) && ndims(A)==4 && size(A,4)==3
        % Extract u and w
        Uu = A(:,:,:,1);   % [Nt,Nx,Nz]
        Uw = A(:,:,:,3);   % [Nt,Nx,Nz]

        % Convert to Tensor [2,Nx,Nz,Nt]
        Tensor = zeros(2, size(A,2), size(A,3), size(A,1), 'like', A);
        Tensor(1,:,:,:) = permute(Uu, [4 2 3 1]);   % -> [1,Nx,Nz,Nt]
        Tensor(2,:,:,:) = permute(Uw, [4 2 3 1]);   % -> [1,Nx,Nz,Nt]

        fprintf("Using S.U with size [Nt,Nx,Nz,3]; extracted components u=1 and w=3.\n");
        return;
    end
end

error("Could not build Tensor from MAT file. Expected variable U of size [Nt,Nx,Nz,3].");
end

function [err_u, err_uw] = computeErrVAE(enc, dec, DataN_all, DataFluc_all, ...
    muC, stdC, uMean, wMean, Nx, Nz, evalIdx)
% Normalized error on fluctuations: err = SSE/EN

SSE_u = 0; EN_u = 0;
SSE_uw = 0; EN_uw = 0;

for ii = 1:numel(evalIdx)
    t = evalIdx(ii);

    Xt = dlarray(single(DataN_all(:,:,:,t)), "SSCB");
    try
        [mu, ~] = forward(enc, Xt);
    catch
        mu = forward(enc, Xt);
    end

    XrecN = forward(dec, mu);
    XrecN = centerCropSSCB(XrecN, Nx, Nz);
    XrecN = squeeze(gather(extractdata(XrecN))); % Nx x Nz x 2

    % TOTAL physical recon
    uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
    wRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

    % fluctuations
    uRecP = uRec - uMean;
    wRecP = wRec - wMean;

    uTrueP = squeeze(DataFluc_all(:,:,1,t));
    wTrueP = squeeze(DataFluc_all(:,:,2,t));

    du = uTrueP - uRecP;
    dw = wTrueP - wRecP;

    SSE_u  = SSE_u  + sum(du(:).^2);
    EN_u   = EN_u   + sum(uTrueP(:).^2);

    SSE_uw = SSE_uw + sum(du(:).^2) + sum(dw(:).^2);
    EN_uw  = EN_uw  + sum(uTrueP(:).^2) + sum(wTrueP(:).^2);
end

err_u  = SSE_u  / max(EN_u,  1e-12);
err_uw = SSE_uw / max(EN_uw, 1e-12);
end

function [err_u_r, err_uw_r] = computeErrPOD(POD, Tensor, evalIdx)
% POD reconstruction error on fluctuations, for each rank in POD.ranks.
% Error definition: err = SSE/EN

Nx = POD.Nx;
Nz = POD.Nz;
ranks = POD.ranks(:);
Nt = size(Tensor,4);
Ndof = 2*Nx*Nz;

% Build U(:,t) = [u(:); w(:)]
U = zeros(Ndof, Nt);
for t = 1:Nt
    u = squeeze(Tensor(1,:,:,t));
    w = squeeze(Tensor(2,:,:,t));
    U(:,t) = [u(:); w(:)];
end

Umean = double(POD.Umean);
Uf    = U - Umean;

Phi = POD.Phi;
S   = POD.S;
V   = POD.V;

kEval = evalIdx(:);
kEval = kEval(kEval>=1 & kEval<=Nt);

err_u_r  = zeros(numel(ranks),1);
err_uw_r = zeros(numel(ranks),1);

for i = 1:numel(ranks)
    r = min(ranks(i), size(Phi,2));

    SSE_u = 0; EN_u = 0;
    SSE_uw = 0; EN_uw = 0;

    for kk = 1:numel(kEval)
        k = kEval(kk);

        uf_t   = Uf(:,k);
        uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(k,1:r)');

        uTrueP = uf_t(1:Nx*Nz);
        wTrueP = uf_t(Nx*Nz+1:end);

        uRecP  = uf_hat(1:Nx*Nz);
        wRecP  = uf_hat(Nx*Nz+1:end);

        du = uTrueP - uRecP;
        dw = wTrueP - wRecP;

        SSE_u  = SSE_u  + sum(du.^2);
        EN_u   = EN_u   + sum(uTrueP.^2);

        SSE_uw = SSE_uw + sum(du.^2) + sum(dw.^2);
        EN_uw  = EN_uw  + sum(uTrueP.^2) + sum(wTrueP.^2);
    end

    err_u_r(i)  = SSE_u  / max(EN_u,  1e-12);
    err_uw_r(i) = SSE_uw / max(EN_uw, 1e-12);
end
end

function [uRec, wRec, uTrue, wTrue] = reconstructOneVAE(enc, dec, DataN_all, Data_all, ...
    muC, stdC, Nx, Nz, t)
% Reconstruct single snapshot t (TOTAL physical fields)

Xt = dlarray(single(DataN_all(:,:,:,t)), "SSCB");
try
    [mu, ~] = forward(enc, Xt);
catch
    mu = forward(enc, Xt);
end

XrecN = forward(dec, mu);
XrecN = centerCropSSCB(XrecN, Nx, Nz);
XrecN = squeeze(gather(extractdata(XrecN)));

uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
wRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

uTrue = squeeze(Data_all(:,:,1,t));
wTrue = squeeze(Data_all(:,:,2,t));
end

function [uRec, wRec] = reconstructOnePOD(POD, Tensor, tPlot, r)
% Reconstruct TOTAL fields at tPlot using POD rank r

Nx = POD.Nx;
Nz = POD.Nz;

Phi   = POD.Phi;
S     = POD.S;
V     = POD.V;
Umean = double(POD.Umean);

r = min(r, size(Phi,2));

uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(tPlot,1:r)');
u_full = uf_hat + Umean;

uRec = reshape(u_full(1:Nx*Nz), Nx, Nz);
wRec = reshape(u_full(Nx*Nz+1:end), Nx, Nz);
end

function Xc = centerCropSSCB(X, Nx, Nz)
% Center-crop dlarray [H,W,C,B] -> [Nx,Nz,C,B]
sz = size(X);
H = sz(1); W = sz(2);

if H == Nx && W == Nz
    Xc = X;
    return;
end

r0 = floor((H - Nx)/2) + 1;
c0 = floor((W - Nz)/2) + 1;
r1 = r0 + Nx - 1;
c1 = c0 + Nz - 1;

r0 = max(1, r0); c0 = max(1, c0);
r1 = min(H, r1); c1 = min(W, c1);

Xc = X(r0:r1, c0:c1, :, :);

sz2 = size(Xc);
if sz2(1) ~= Nx || sz2(2) ~= Nz
    Xc = Xc(1:min(Nx,sz2(1)), 1:min(Nz,sz2(2)), :, :);
end
end