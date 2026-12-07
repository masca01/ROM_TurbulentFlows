%% ============================================================
% Reconstruct snapshots using a TRAINED beta-VAE (bestModel_betaVAE.mat)
%
% Loads:
%   - bestEnc, bestDec (dlnetwork)
%   - muC, stdC, Nx, Ny, latentDim, beta (saved at training)
%
% Then:
%   - Loads the original TensorRe100.mat
%   - Normalizes with the SAME muC/stdC
%   - Reconstructs chosen snapshot indices
%   - Plots true vs recon vs error (u and v)
%   - Computes metrics:
%       * MSE_norm  : MSE in normalized space
%       * MSE_phys  : MSE in physical units
%       * Ek_u      : energy capture (%) on u' (fluctuations)
%       * Ek_uv     : energy capture (%) on (u',v') (fluctuations)
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% ----------- Locate Data Folder (2 levels up) -----------
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

%% ----------- Load trained model -----------
modelFile = "bestModel_betaVAE.mat";
S = load(modelFile);

if isfield(S,"bestEnc"), enc = S.bestEnc; elseif isfield(S,"enc"), enc = S.enc; else, error("bestEnc not found in %s.", modelFile); end
if isfield(S,"bestDec"), dec = S.bestDec; elseif isfield(S,"dec"), dec = S.dec; else, error("bestDec not found in %s.", modelFile); end

muC  = S.muC;
stdC = S.stdC;
Nx   = S.Nx;
Ny   = S.Ny;

fprintf("Loaded model: %s\n", modelFile);
if isfield(S,"latentDim") && isfield(S,"beta")
    fprintf("Model expects Nx=%d Ny=%d | latentDim=%d | beta=%.4g\n", Nx, Ny, S.latentDim, S.beta);
else
    fprintf("Model expects Nx=%d Ny=%d\n", Nx, Ny);
end

%% ----------- Load dataset -----------
load(fullfile(dataFolder, 'ModelFLOW', 'TensorRe100.mat')); % Tensor [2,Nx,Ny,Nt]
C   = size(Tensor,1);
NxD = size(Tensor,2);
NyD = size(Tensor,3);
Nt  = size(Tensor,4);

assert(C==2, "Expected C=2.");
assert(NxD==Nx && NyD==Ny, "Data size (%dx%d) != model size (%dx%d).", NxD, NyD, Nx, Ny);

Data = permute(Tensor, [2 3 1 4]);  % [Nx,Ny,2,Nt]
fprintf("Loaded data: Nx=%d Ny=%d Nt=%d\n", Nx, Ny, Nt);

%% ----------- Mean and fluctuations (for Ek like paper) -----------
uMean = mean(Data(:,:,1,:), 4);
vMean = mean(Data(:,:,2,:), 4);

DataFluc = Data;
DataFluc(:,:,1,:) = Data(:,:,1,:) - uMean;
DataFluc(:,:,2,:) = Data(:,:,2,:) - vMean;

%% ----------- Normalize using saved muC/stdC -----------
DataN = Data;
for c = 1:2
    DataN(:,:,c,:) = (Data(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
end

% Quick sanity
if ~all(isfinite(DataN(:)))
    warning("DataN contains non-finite values. Check muC/stdC or Tensor for NaNs/Infs.");
end

%% ----------- Choose snapshots to reconstruct -----------
kList = [1, round(Nt/3), round(2*Nt/3), Nt];   % example indices
kList = unique(max(1, min(Nt, kList)));

%% ----------- Reconstruct and plot -----------
for kk = 1:numel(kList)
    k = kList(kk);

    % Normalized input (SSCB)
    Xk = dlarray(single(DataN(:,:,:,k)), "SSCB");   % Nx x Ny x 2 x 1

    % Encode -> (mu, logVar) if available
    try
        [mu, ~] = forward(enc, Xk);
    catch
        mu = forward(enc, Xk); % encoder returns only mu
    end

    % Decode using deterministic latent (mu)
    XrecN_dl = forward(dec, mu);
    XrecN_dl = centerCropSSCB(XrecN_dl, Nx, Ny);

    XrecN = squeeze(gather(extractdata(XrecN_dl))); % Nx x Ny x 2 (normalized)

    % True normalized
    xtrueN = squeeze(gather(extractdata(Xk)));      % Nx x Ny x 2 (normalized)

    % --- Metrics: normalized-space MSE ---
    mseNorm = mean((XrecN(:) - xtrueN(:)).^2);

    % De-normalize to physical units (TOTAL fields)
    uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
    vRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

    % True physical TOTAL fields
    uTrue = squeeze(Data(:,:,1,k));
    vTrue = squeeze(Data(:,:,2,k));

    % Errors (physical TOTAL)
    uErr = uRec - uTrue;
    vErr = vRec - vTrue;

    % --- Metrics: physical-space MSE (TOTAL) ---
    msePhys = mean([uErr(:); vErr(:)].^2);

    % --- Ek metrics (paper-style on fluctuations u',v') ---
    % True fluctuations for snapshot k
    uTrueP = squeeze(DataFluc(:,:,1,k));
    vTrueP = squeeze(DataFluc(:,:,2,k));

    % Reconstructed fluctuations MUST use same mean fields
    uRecP = uRec - uMean;
    vRecP = vRec - vMean;

    % Single-snapshot Ek_u and Ek_uv (parentheses corrected)
    Ek_u = (1 - ( ...
        sum((uTrueP(:) - uRecP(:)).^2) / max(sum(uTrueP(:).^2), 1e-12) ...
        )) * 100;

    Ek_uv = (1 - ( ...
        ( sum((uTrueP(:) - uRecP(:)).^2) + sum((vTrueP(:) - vRecP(:)).^2) ) ...
        / max( sum(uTrueP(:).^2) + sum(vTrueP(:).^2), 1e-12 ) ...
        )) * 100;

    fprintf("\nSnapshot k=%d | MSE_norm=%.6f | MSE_phys=%.6e | Ek_u=%.2f%% | Ek_uv=%.2f%%\n", ...
        k, mseNorm, msePhys, Ek_u, Ek_uv);

    % Plot: true / recon / error (u and v)
    figure; tiledlayout(2,3,"Padding","compact","TileSpacing","compact");

    nexttile; imagesc(uTrue); axis image; colorbar; title(sprintf("u true (k=%d)",k));
    nexttile; imagesc(uRec);  axis image; colorbar; title("u recon");
    nexttile; imagesc(uErr);  axis image; colorbar; title("u error");

    nexttile; imagesc(vTrue); axis image; colorbar; title("v true");
    nexttile; imagesc(vRec);  axis image; colorbar; title("v recon");
    nexttile; imagesc(vErr);  axis image; colorbar; title("v error");

    sgtitle(sprintf("Reconstruction | k=%d | MSEn=%.4f | Ek_u=%.1f%%", k, mseNorm, Ek_u));
end

%% ========================== HELPERS ==========================

function Xc = centerCropSSCB(X, Nx, Ny)
% Center-crop dlarray [H,W,C,B] -> [Nx,Ny,C,B]
sz = size(X);
H = sz(1); W = sz(2);

if H == Nx && W == Ny
    Xc = X; return;
end

r0 = floor((H - Nx)/2) + 1;
c0 = floor((W - Ny)/2) + 1;
r1 = r0 + Nx - 1;
c1 = c0 + Ny - 1;

r0 = max(1, r0); c0 = max(1, c0);
r1 = min(H, r1); c1 = min(W, c1);

Xc = X(r0:r1, c0:c1, :, :);

% Final safety (rare)
sz2 = size(Xc);
if sz2(1) ~= Nx || sz2(2) ~= Ny
    Xc = Xc(1:min(Nx,sz2(1)), 1:min(Ny,sz2(2)), :, :);
end
end