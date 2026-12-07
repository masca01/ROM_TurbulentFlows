%% ============================================================
% Compare POD vs beta-VAE using saved results (CHANNEL EDGE FLOW)
%
% Figure 1: Ek vs POD rank + VAE horizontal line
% Figure 2: ERR (SSE/EN) vs POD rank + VAE horizontal line
% Figure 3: Fields at tPlot (ONLY): TRUE | POD | beta-VAE  (u row, v row)
% Figure 4: Error maps at tPlot: VAE err and POD err (u and v)
%
% Case:
% channelEdge_256x256_Nt4000_UVW.mat
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% -------------------- USER: file names --------------------

currentFile = mfilename('fullpath');        % .../ROM_TurbulentFlows/CODE
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));                      % .../Project

podFile = fullfile(root2Up, 'ROM_TurbulentFlows_bestModels', 'resultsPOD_channelEdge.mat');
vaeFile = fullfile(root2Up, 'ROM_TurbulentFlows_bestModels', 'bestModel_betaVAE_channelEdge_256x256_Nt4000_UVW_Nt20_lat53_betaem04_bs32_ep300_lr3em04.mat');

% Data location
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

edgeFolder = fullfile(dataFolder, 'CHANNEL_Turbulence');
edgeFiles  = dir(fullfile(edgeFolder, 'channelEdge_256x256_Nt4000_UVW.mat'));
dataFile = fullfile(edgeFolder, edgeFiles.name);

fprintf('Using data file: %s\n', dataFile);

%% -------------------- Load POD results --------------------
Sp = load(podFile);
POD = Sp.resultsPOD_channelEdge;
fprintf("Loaded POD results: %s\n", podFile);

% Grid sizes
if isfield(POD,'Nx')
    Nx = POD.Nx;
else
    error('POD.Nx not found.');
end

if isfield(POD,'Ny')
    Ny = POD.Ny;
elseif isfield(POD,'Nz')
    Ny = POD.Nz;   % fallback if old naming was kept
else
    error('Neither Ny nor Nz found in POD struct.');
end

% Ranks
if isfield(POD,'ranks')
    ranks = POD.ranks(:);
else
    error('POD.ranks not found.');
end

% Energy curves
if isfield(POD,'Ek_u_ranks')
    EkPOD_u = POD.Ek_u_ranks(:);
elseif isfield(POD,'Ek_u')
    EkPOD_u = POD.Ek_u(:);
else
    error('Could not find Ek_u field in POD struct.');
end

if isfield(POD,'Ek_uv_ranks')
    EkPOD_uv = POD.Ek_uv_ranks(:);
elseif isfield(POD,'Ek_uv')
    EkPOD_uv = POD.Ek_uv(:);
elseif isfield(POD,'Ek_uw_ranks')
    warning('Using POD.Ek_uw_ranks as combined energy field.');
    EkPOD_uv = POD.Ek_uw_ranks(:);
elseif isfield(POD,'Ek_uw')
    warning('Using POD.Ek_uw as combined energy field.');
    EkPOD_uv = POD.Ek_uw(:);
elseif isfield(POD,'Ek_v_ranks')
    warning('Combined Ek_uv not found. Using Ek_v_ranks instead.');
    EkPOD_uv = POD.Ek_v_ranks(:);
elseif isfield(POD,'Ek_v')
    warning('Combined Ek_uv not found. Using Ek_v instead.');
    EkPOD_uv = POD.Ek_v(:);
else
    error('Could not find Ek_uv / Ek_uw / Ek_v field in POD struct.');
end

%% -------------------- Load beta-VAE best model --------------------
Sv = load(vaeFile);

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

assert(isfield(Sv,"muC") && isfield(Sv,"stdC"), ...
    "muC/stdC not found in %s.", vaeFile);

muC  = Sv.muC;
stdC = Sv.stdC;

NxV = Nx;
NyV = Ny;
if isfield(Sv,"Nx"), NxV = Sv.Nx; end
if isfield(Sv,"Ny")
    NyV = Sv.Ny;
elseif isfield(Sv,"Nz")
    NyV = Sv.Nz;
end

assert(NxV==Nx && NyV==Ny, ...
    "VAE Nx,Ny (%d,%d) mismatch POD (%d,%d).", NxV,NyV,Nx,Ny);

latentDim = NaN;
beta = NaN;
if isfield(Sv,"latentDim"), latentDim = Sv.latentDim; end
if isfield(Sv,"beta"), beta = Sv.beta; end

fprintf("Loaded beta-VAE model: %s\n", vaeFile);
if ~isnan(latentDim) && ~isnan(beta)
    fprintf("beta-VAE: latentDim=%d | beta=%.4g\n", latentDim, beta);
end

%% -------------------- Load dataset --------------------
Sd = load(dataFile);
Tensor = getChannelEdgeTensor(Sd);

C   = size(Tensor,1);
NxD = size(Tensor,2);
NyD = size(Tensor,3);
Nt  = size(Tensor,4);

assert(C==2, "Expected Tensor with C=2 (u,v).");
assert(NxD==Nx && NyD==Ny, ...
    "Tensor size mismatch with POD/VAE. Tensor=(%d,%d), POD/VAE=(%d,%d)", ...
    NxD,NyD,Nx,Ny);

fprintf("Loaded dataset: %s\n", dataFile);
fprintf("Tensor size = [%d, %d, %d, %d]\n", C, NxD, NyD, Nt);

% Data as [Nx,Ny,2,Nt]
Data = permute(Tensor, [2 3 1 4]);

% Mean fields for fluctuations
uMean = mean(Data(:,:,1,:), 4);
vMean = mean(Data(:,:,2,:), 4);

DataFluc = Data;
DataFluc(:,:,1,:) = Data(:,:,1,:) - uMean;
DataFluc(:,:,2,:) = Data(:,:,2,:) - vMean;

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
[errVAE_u, errVAE_uv] = computeErrVAE(enc, dec, DataN, DataFluc, ...
    muC, stdC, uMean, vMean, Nx, Ny, evalIdx);

EkVAE_u  = (1 - errVAE_u)  * 100;
EkVAE_uv = (1 - errVAE_uv) * 100;

fprintf("\n=== beta-VAE metrics on eval set ===\n");
fprintf("Ek_u   = %.2f%%\n", EkVAE_u);
fprintf("Ek_uv  = %.2f%%\n", EkVAE_uv);
fprintf("err_u  = %.6f  (SSE/EN)\n", errVAE_u);
fprintf("err_uv = %.6f  (SSE/EN)\n\n", errVAE_uv);

%% -------------------- POD: ERR vs rank on SAME evalIdx --------------------
[errPOD_u_r, errPOD_uv_r] = computeErrPOD(POD, Tensor, evalIdx);

%% -------------------- Figure 1: Ek vs POD rank + VAE lines --------------------
figure('Name','Ek comparison: POD vs beta-VAE','Color','w');
plot(ranks, EkPOD_u,  'o-', 'LineWidth', 1.5); hold on;
plot(ranks, EkPOD_uv, 's-', 'LineWidth', 1.5);
yline(EkVAE_u,  '--', sprintf('beta-VAE Ek = %.2f%%', EkVAE_u), 'LineWidth', 1.5);
%yline(EkVAE_uv, '--', sprintf('beta-VAE Ek_{uv} = %.2f%%', EkVAE_uv), 'LineWidth', 1.5);
yline(EkVAE_uv, '--', 'LineWidth', 1.5);
grid on; xlabel('POD rank r'); ylabel('E_k (%)');
title('Energy reconstruction comparison (fluctuations)');
legend('POD Ek_u','POD Ek_{uv}','Location','best');

%% -------------------- Figure 2: ERR vs POD rank + VAE lines --------------------
figure('Name','Error comparison: POD vs beta-VAE','Color','w');
plot(ranks, errPOD_u_r,  'o-', 'LineWidth', 1.5); hold on;
plot(ranks, errPOD_uv_r, 's-', 'LineWidth', 1.5);
yline(errVAE_u,  '--', sprintf('beta-VAE err = %.4f', errVAE_u), 'LineWidth', 1.5);
%yline(errVAE_uv, '--', sprintf('beta-VAE err_{uv} = %.4f', errVAE_uv), 'LineWidth', 1.5);
yline(errVAE_uv, '--', 'LineWidth', 1.5);
grid on; xlabel('POD rank r'); ylabel('Normalized reconstruction error (SSE/EN)');
title('Reconstruction error on fluctuations (lower is better)');
legend('POD err_u','POD err_{uv}','Location','best');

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
[uRecVAE, vRecVAE, uTrue, vTrue] = reconstructOneVAE(enc, dec, DataN, Data, ...
    muC, stdC, Nx, Ny, tPlot);

% POD recon (TOTAL physical)
[~, bestI] = min(abs(EkPOD_u - EkVAE_u));

rBest = ranks(bestI);
rBest = 20;

[uRecPOD, vRecPOD] = reconstructOnePOD(POD, tPlot, rBest);

%% -------------------- Figure 3: ONLY true + POD + VAE --------------------
clim_u = [min(uTrue(:)) max(uTrue(:))];
clim_v = [min(vTrue(:)) max(vTrue(:))];

figure('Name','Fields at tPlot: TRUE vs POD vs beta-VAE','Color','w');
tiledlayout(2,3,"Padding","compact","TileSpacing","compact");

% u row
nexttile; imagesc(uTrue);   axis image; colormap(gca, redblue); colorbar; title('u TRUE'); clim(clim_u);
nexttile; imagesc(uRecPOD); axis image; colormap(gca, redblue); colorbar; title('u POD'); clim(clim_u);
nexttile; imagesc(uRecVAE); axis image; colormap(gca, redblue); colorbar; title('u beta-VAE'); clim(clim_u);

% v row
nexttile; imagesc(vTrue);   axis image; colormap(gca, redblue); colorbar; title('v TRUE'); clim(clim_v);
nexttile; imagesc(vRecPOD); axis image; colormap(gca, redblue); colorbar; title('v POD'); clim(clim_v);
nexttile; imagesc(vRecVAE); axis image; colormap(gca, redblue); colorbar; title('v beta-VAE'); clim(clim_v);

%% -------------------- Figure 4: Error maps --------------------
uErrVAE = uRecVAE - uTrue;
vErrVAE = vRecVAE - vTrue;

uErrPOD = uRecPOD - uTrue;
vErrPOD = vRecPOD - vTrue;

figure('Name','Error maps at tPlot: beta-VAE vs POD','Color','w');
tiledlayout(2,2,"Padding","compact","TileSpacing","compact");

nexttile; imagesc(uErrVAE); axis image; colormap(gca, redblue); colorbar; title('u VAE err');
nexttile; imagesc(uErrPOD); axis image; colormap(gca, redblue); colorbar; title('u POD err');

nexttile; imagesc(vErrVAE); axis image; colormap(gca, redblue); colorbar; title('v VAE err');
nexttile; imagesc(vErrPOD); axis image; colormap(gca, redblue); colorbar; title('v POD err');


%% -------------------- Summary --------------------
fprintf("=== Summary ===\n");
fprintf("Using snapshot tPlot=%d\n", tPlot);
fprintf("Chosen POD rank for field compare: rBest=%d (closest Ek_u)\n", rBest);
fprintf("beta-VAE: Ek_u=%.2f%%, Ek_uv=%.2f%% | err_u=%.6f, err_uv=%.6f\n", ...
    EkVAE_u, EkVAE_uv, errVAE_u, errVAE_uv);

%% ========================== FUNCTIONS ==========================

function Tensor = getChannelEdgeTensor(S)
% Build Tensor [2,Nx,Ny,Nt] = [u; v]
%
% Supported formats:
%   1) U : [Nt, Nx, Ny, 3]  -> components [u,v,w]
%   2) Tensor already stored as [2,Nx,Ny,Nt]
%   3) u and v separately as [Nt,Nx,Ny]

if isfield(S,'U')
    A = S.U;

    if isnumeric(A) && ndims(A)==4 && size(A,4)==3
        Uu = A(:,:,:,1);   % [Nt,Nx,Ny]
        Uv = A(:,:,:,2);   % [Nt,Nx,Ny]

        Tensor = zeros(2, size(A,2), size(A,3), size(A,1), 'like', A);
        Tensor(1,:,:,:) = permute(Uu, [4 2 3 1]);
        Tensor(2,:,:,:) = permute(Uv, [4 2 3 1]);

        fprintf("Using S.U with size [Nt,Nx,Ny,3]; extracted u=1 and v=2.\n");
        return;
    end
end

if isfield(S,'Tensor')
    A = S.Tensor;
    if isnumeric(A) && ndims(A)==4 && size(A,1)==2
        Tensor = A;
        fprintf("Using S.Tensor directly with size [2,Nx,Ny,Nt].\n");
        return;
    end
end

if isfield(S,'u') && isfield(S,'v')
    Uu = S.u;
    Uv = S.v;

    if isnumeric(Uu) && isnumeric(Uv) && ndims(Uu)==3 && ndims(Uv)==3
        Tensor = zeros(2, size(Uu,2), size(Uu,3), size(Uu,1), 'like', Uu);
        Tensor(1,:,:,:) = permute(Uu, [4 2 3 1]);
        Tensor(2,:,:,:) = permute(Uv, [4 2 3 1]);
        fprintf("Using separate variables S.u and S.v with size [Nt,Nx,Ny].\n");
        return;
    end
end

error(['Could not build Tensor from MAT file.\n' ...
       'Expected one of:\n' ...
       '  - U      of size [Nt,Nx,Ny,3]\n' ...
       '  - Tensor of size [2,Nx,Ny,Nt]\n' ...
       '  - u and v of size [Nt,Nx,Ny]\n']);
end

function [err_u, err_uv] = computeErrVAE(enc, dec, DataN_all, DataFluc_all, ...
    muC, stdC, uMean, vMean, Nx, Ny, evalIdx)
% Normalized error on fluctuations: err = SSE/EN

SSE_u = 0; EN_u = 0;
SSE_uv = 0; EN_uv = 0;

for ii = 1:numel(evalIdx)
    t = evalIdx(ii);

    Xt = dlarray(single(DataN_all(:,:,:,t)), "SSCB");
    try
        [mu, ~] = forward(enc, Xt);
    catch
        mu = forward(enc, Xt);
    end

    XrecN = forward(dec, mu);
    XrecN = centerCropSSCB(XrecN, Nx, Ny);
    XrecN = squeeze(gather(extractdata(XrecN))); % Nx x Ny x 2

    % TOTAL physical recon
    uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
    vRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

    % fluctuations
    uRecP = uRec - uMean;
    vRecP = vRec - vMean;

    uTrueP = squeeze(DataFluc_all(:,:,1,t));
    vTrueP = squeeze(DataFluc_all(:,:,2,t));

    du = uTrueP - uRecP;
    dv = vTrueP - vRecP;

    SSE_u  = SSE_u  + sum(du(:).^2);
    EN_u   = EN_u   + sum(uTrueP(:).^2);

    SSE_uv = SSE_uv + sum(du(:).^2) + sum(dv(:).^2);
    EN_uv  = EN_uv  + sum(uTrueP(:).^2) + sum(vTrueP(:).^2);
end

err_u  = SSE_u  / max(EN_u,  1e-12);
err_uv = SSE_uv / max(EN_uv, 1e-12);
end

function [err_u_r, err_uv_r] = computeErrPOD(POD, Tensor, evalIdx)
% POD reconstruction error on fluctuations, for each rank in POD.ranks.
% Error definition: err = SSE/EN

if isfield(POD,'Nx')
    Nx = POD.Nx;
else
    error('POD.Nx not found.');
end

if isfield(POD,'Ny')
    Ny = POD.Ny;
elseif isfield(POD,'Nz')
    Ny = POD.Nz;
else
    error('Neither Ny nor Nz found in POD struct.');
end

ranks = POD.ranks(:);
Nt = size(Tensor,4);
Ndof = 2*Nx*Ny;

% Build U(:,t) = [u(:); v(:)]
U = zeros(Ndof, Nt);
for t = 1:Nt
    u = squeeze(Tensor(1,:,:,t));
    v = squeeze(Tensor(2,:,:,t));
    U(:,t) = [u(:); v(:)];
end

Umean = double(POD.Umean);
Uf    = U - Umean;

Phi = POD.Phi;
S   = POD.S;
V   = POD.V;

kEval = evalIdx(:);
kEval = kEval(kEval>=1 & kEval<=Nt);

err_u_r  = zeros(numel(ranks),1);
err_uv_r = zeros(numel(ranks),1);

for i = 1:numel(ranks)
    r = min(ranks(i), size(Phi,2));

    SSE_u = 0; EN_u = 0;
    SSE_uv = 0; EN_uv = 0;

    for kk = 1:numel(kEval)
        k = kEval(kk);

        uf_t   = Uf(:,k);
        uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(k,1:r)');

        uTrueP = uf_t(1:Nx*Ny);
        vTrueP = uf_t(Nx*Ny+1:end);

        uRecP  = uf_hat(1:Nx*Ny);
        vRecP  = uf_hat(Nx*Ny+1:end);

        du = uTrueP - uRecP;
        dv = vTrueP - vRecP;

        SSE_u  = SSE_u  + sum(du.^2);
        EN_u   = EN_u   + sum(uTrueP.^2);

        SSE_uv = SSE_uv + sum(du.^2) + sum(dv.^2);
        EN_uv  = EN_uv  + sum(uTrueP.^2) + sum(vTrueP.^2);
    end

    err_u_r(i)  = SSE_u  / max(EN_u,  1e-12);
    err_uv_r(i) = SSE_uv / max(EN_uv, 1e-12);
end
end

function [uRec, vRec, uTrue, vTrue] = reconstructOneVAE(enc, dec, DataN_all, Data_all, ...
    muC, stdC, Nx, Ny, t)
% Reconstruct single snapshot t (TOTAL physical fields)

Xt = dlarray(single(DataN_all(:,:,:,t)), "SSCB");
try
    [mu, ~] = forward(enc, Xt);
catch
    mu = forward(enc, Xt);
end

XrecN = forward(dec, mu);
XrecN = centerCropSSCB(XrecN, Nx, Ny);
XrecN = squeeze(gather(extractdata(XrecN)));

uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
vRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

uTrue = squeeze(Data_all(:,:,1,t));
vTrue = squeeze(Data_all(:,:,2,t));
end

function [uRec, vRec] = reconstructOnePOD(POD, tPlot, r)
% Reconstruct TOTAL fields at tPlot using POD rank r

if isfield(POD,'Nx')
    Nx = POD.Nx;
else
    error('POD.Nx not found.');
end

if isfield(POD,'Ny')
    Ny = POD.Ny;
elseif isfield(POD,'Nz')
    Ny = POD.Nz;
else
    error('Neither Ny nor Nz found in POD struct.');
end

Phi   = POD.Phi;
S     = POD.S;
V     = POD.V;
Umean = double(POD.Umean);

r = min(r, size(Phi,2));

uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(tPlot,1:r)');
u_full = uf_hat + Umean;

uRec = reshape(u_full(1:Nx*Ny), Nx, Ny);
vRec = reshape(u_full(Nx*Ny+1:end), Nx, Ny);
end

function Xc = centerCropSSCB(X, Nx, Ny)
% Center-crop dlarray [H,W,C,B] -> [Nx,Ny,C,B]

sz = size(X);
H = sz(1);
W = sz(2);

if H == Nx && W == Ny
    Xc = X;
    return;
end

r0 = floor((H - Nx)/2) + 1;
c0 = floor((W - Ny)/2) + 1;
r1 = r0 + Nx - 1;
c1 = c0 + Ny - 1;

r0 = max(1, r0);
c0 = max(1, c0);
r1 = min(H, r1);
c1 = min(W, c1);

Xc = X(r0:r1, c0:c1, :, :);

sz2 = size(Xc);
if sz2(1) ~= Nx || sz2(2) ~= Ny
    Xc = Xc(1:min(Nx,sz2(1)), 1:min(Ny,sz2(2)), :, :);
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