%% ============================================================
% POD for BOX (ISOTROPIC) TURBULENCE x-z plane
%
% POD over FULL time domain + compare multiple reconstruction ranks
% Plot in-plane reconstructions (u, v, w) on x-z plane
% + SAVE RESULTS (AS resultsPOD_box STRUCT) for comparison with beta-VAE
%
% Input:
%   U  : [Nt, Nz, Nx, 3]  single   (u,v,w)
%   plus:
%     x_points [1xNx], z_points [1xNz], times [1xNt]   (optional)
%
% Output:
%   resultsPOD_box.mat  (saved to ROM_TurbulentFlows_bestModels)
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% ----------- Locate folders -----------
currentFile      = mfilename('fullpath');
codeFolder       = fileparts(currentFile);
root2Up          = fileparts(fileparts(codeFolder));
dataFolder       = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');
bestModelsFolder = fullfile(root2Up, 'ROM_TurbulentFlows_bestModels');

%% ----------- Load BOX plane data -----------
boxFolder = fullfile(dataFolder, 'BOX_Turbulence');

[fileName, filePath] = uigetfile(fullfile(boxFolder, '*.mat'), ...
    'Select BOX turbulence MAT file (U with 3 components)');
if isequal(fileName, 0)
    error('No file selected.');
end
inFile = fullfile(filePath, fileName);

S = load(inFile);
fprintf('Loaded: %s\n', inFile);

if ~isfield(S, 'x_points') || ~isfield(S, 'z_points')
    error('File must contain x_points and z_points.');
end
x = S.x_points(:)';
z = S.z_points(:)';

if isfield(S, 'U') && size(S.U, 4) == 3
    V = S.U;
    fprintf('Using S.U [Nt,Nz,Nx,3] — components: u, v, w\n');
elseif isfield(S, 'UW')
    error('File only has UW (2 components). POD_box requires all 3 components (U field).');
else
    error('File must contain U of size [Nt,Nz,Nx,3].');
end

if isfield(S, 'times')
    times = S.times(:)';
else
    times = (1:size(V,1))';
end

[Nt, Nz, Nx, ~] = size(V);
fprintf('BOX data: Nt=%d, Nz=%d, Nx=%d | Using comps: u, v, w\n', Nt, Nz, Nx);

[Xg, Zg] = meshgrid(x, z);

%% -------------------- USER CHOICES --------------------
tStart = 1;
tEnd   = Nt;
Tw     = tEnd - tStart + 1;

tPlot = min(round(0.5 * Nt), Nt);
tPlot = min(max(tPlot, tStart), tEnd);
kPlot = tPlot - tStart + 1;

ranks = [1 5 10 20];
ranks = unique(ranks(ranks >= 1), 'stable');

nLevels = 100;

stride  = 1;
evalIdx = tStart:stride:tEnd;

saveFile = fullfile(bestModelsFolder, "resultsPOD_box.mat");

%% -------------------- BUILD SNAPSHOT MATRIX --------------------
% [u(:); v(:); w(:)] per snapshot — Ndof = 3*Nz*Nx
Ndof = 3 * Nz * Nx;
U    = zeros(Ndof, Tw, 'single');

for k = 1:Tw
    t = tStart + (k - 1);
    u = squeeze(V(t,:,:,1));
    vi = squeeze(V(t,:,:,2));
    w  = squeeze(V(t,:,:,3));
    U(:,k) = [u(:); vi(:); w(:)];
end

Umean = mean(U, 2);
Uf    = U - Umean;

%% -------------------- POD via economy SVD --------------------
fprintf('\nComputing POD via econ SVD on Uf=[%d x %d]...\n', size(Uf,1), size(Uf,2));
[Phi, Ssvd, Vsvd] = svd(double(Uf), 'econ');
sing   = diag(Ssvd);
energy = sing.^2 / sum(sing.^2);

figure('Name','POD Energy Spectrum','Color','w');
semilogy(energy, 'o-', 'LineWidth', 1.2); grid on
xlabel('Mode'); ylabel('Energy fraction (log)');
title('POD energy spectrum (BOX x-z plane, u, v, w)');

%% -------------------- TRUE FIELDS at tPlot --------------------
u_true = squeeze(V(tPlot,:,:,1));
v_true = squeeze(V(tPlot,:,:,2));
w_true = squeeze(V(tPlot,:,:,3));

clim_u = [min(u_true(:)), max(u_true(:))];
clim_v = [min(v_true(:)), max(v_true(:))];
clim_w = [min(w_true(:)), max(w_true(:))];

%% -------------------- Pre-allocate reconstructions at tPlot --------------------
nR          = numel(ranks);
u_hat_ranks = zeros(Nz, Nx, nR, 'single');
v_hat_ranks = zeros(Nz, Nx, nR, 'single');
w_hat_ranks = zeros(Nz, Nx, nR, 'single');

%% -------------------- Helper to reconstruct at kPlot --------------------
    function [u_hat, v_hat, w_hat] = reconPOD(Phi_, Ssvd_, Vsvd_, Umean_, r, k, Nz_, Nx_)
        r = min(r, size(Phi_,2));
        coeff  = Ssvd_(1:r,1:r) * Vsvd_(k,1:r)';
        uf_hat = Phi_(:,1:r) * coeff;
        u_full = single(uf_hat) + Umean_;
        u_hat  = reshape(u_full(1:Nz_*Nx_),               Nz_, Nx_);
        v_hat  = reshape(u_full(Nz_*Nx_+1:2*Nz_*Nx_),     Nz_, Nx_);
        w_hat  = reshape(u_full(2*Nz_*Nx_+1:end),          Nz_, Nx_);
    end

%% -------------------- FIGURE 1: u truth + ranks --------------------
nCols = min(2, nR + 1);
nRows = ceil((nR + 1) / nCols);

figure('Name','u: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(Xg, Zg, u_true, nLevels, 'LineColor','none'); colorbar
axis equal tight; title(sprintf('u true, tIndex=%d', tPlot)); xlabel('x'); ylabel('z');
clim(clim_u);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));
    [u_hat, v_hat, w_hat] = reconPOD(Phi, Ssvd, Vsvd, Umean, r, kPlot, Nz, Nx);
    u_hat_ranks(:,:,i) = u_hat;
    v_hat_ranks(:,:,i) = v_hat;
    w_hat_ranks(:,:,i) = w_hat;

    subplot(nRows, nCols, i+1);
    contourf(Xg, Zg, u_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight; title(sprintf('rank %d', r)); xlabel('x'); ylabel('z');
    clim(clim_u);
end
sgtitle(sprintf('u reconstructions at tIndex=%d', tPlot));

%% -------------------- FIGURE 2: v truth + ranks --------------------
figure('Name','v: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(Xg, Zg, v_true, nLevels, 'LineColor','none'); colorbar
axis equal tight; title(sprintf('v true, tIndex=%d', tPlot)); xlabel('x'); ylabel('z');
clim(clim_v);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));
    v_hat = v_hat_ranks(:,:,i);
    subplot(nRows, nCols, i+1);
    contourf(Xg, Zg, v_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight; title(sprintf('rank %d', r)); xlabel('x'); ylabel('z');
    clim(clim_v);
end
sgtitle(sprintf('v reconstructions at tIndex=%d', tPlot));

%% -------------------- FIGURE 3: w truth + ranks --------------------
figure('Name','w: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(Xg, Zg, w_true, nLevels, 'LineColor','none'); colorbar
axis equal tight; title(sprintf('w true, tIndex=%d', tPlot)); xlabel('x'); ylabel('z');
clim(clim_w);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));
    w_hat = w_hat_ranks(:,:,i);
    subplot(nRows, nCols, i+1);
    contourf(Xg, Zg, w_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight; title(sprintf('rank %d', r)); xlabel('x'); ylabel('z');
    clim(clim_w);
end
sgtitle(sprintf('w reconstructions at tIndex=%d', tPlot));

%% -------------------- Error vs rank at tPlot --------------------
uf_true = double(Uf(:, kPlot));

errRel_tPlot   = zeros(nR, 1);
mseFluc_tPlot  = zeros(nR, 1);

for i = 1:nR
    r      = min(ranks(i), size(Phi,2));
    coeff  = Ssvd(1:r,1:r) * Vsvd(kPlot,1:r)';
    uf_hat = double(Phi(:,1:r) * coeff);

    errRel_tPlot(i)  = norm(uf_true - uf_hat) / max(norm(uf_true), 1e-12);
    mseFluc_tPlot(i) = mean((uf_true - uf_hat).^2);
end

figure('Name','Relative reconstruction error vs rank','Color','w');
plot(ranks, errRel_tPlot, 'o-', 'LineWidth', 1.5); grid on
xlabel('Rank r'); ylabel('Relative error (fluctuation) at tPlot');
title(sprintf('POD reconstruction error at tIndex=%d', tPlot));

%% -------------------- Ek metrics vs rank (fluctuations) --------------------
Ek_u_ranks   = zeros(nR, 1);
Ek_uvw_ranks = zeros(nR, 1);

kEval = evalIdx - tStart + 1;

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    SSE_u   = 0; EN_u   = 0;
    SSE_uvw = 0; EN_uvw = 0;

    for kk = 1:numel(kEval)
        k = kEval(kk);

        uf_t   = double(Uf(:,k));
        coeff  = Ssvd(1:r,1:r) * Vsvd(k,1:r)';
        uf_hat = double(Phi(:,1:r) * coeff);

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

    Ek_u_ranks(i)   = (1 - SSE_u   / max(EN_u,   1e-12)) * 100;
    Ek_uvw_ranks(i) = (1 - SSE_uvw / max(EN_uvw, 1e-12)) * 100;

    fprintf("Rank %d | Ek_u = %.2f%% | Ek_uvw = %.2f%% (eval snapshots=%d)\n", ...
        ranks(i), Ek_u_ranks(i), Ek_uvw_ranks(i), numel(kEval));
end

figure('Name','Ek vs rank (POD)','Color','w');
plot(ranks, Ek_u_ranks,   'o-', 'LineWidth', 1.5); hold on;
plot(ranks, Ek_uvw_ranks, 's-', 'LineWidth', 1.5);
grid on; xlabel('Rank r'); ylabel('E_k (%)');
title(sprintf('POD energy reconstruction (fluctuations), eval stride=%d', stride));
legend("Ek_u (u')", "Ek_{uvw} (u',v',w')", 'Location','best');

%% -------------------- SAVE RESULTS --------------------
resultsPOD_box = struct();

resultsPOD_box.file   = inFile;
resultsPOD_box.Nx     = Nx;
resultsPOD_box.Nz     = Nz;
resultsPOD_box.Nt     = Nt;
resultsPOD_box.tStart = tStart;
resultsPOD_box.tEnd   = tEnd;
resultsPOD_box.Tw     = Tw;
resultsPOD_box.tPlot  = tPlot;
resultsPOD_box.kPlot  = kPlot;
resultsPOD_box.ranks  = ranks;
resultsPOD_box.evalIdx = evalIdx;
resultsPOD_box.stride  = stride;
resultsPOD_box.nComp   = 3;

resultsPOD_box.x_points = x;
resultsPOD_box.z_points = z;
resultsPOD_box.times    = times;

resultsPOD_box.Phi   = Phi;
resultsPOD_box.S     = Ssvd;
resultsPOD_box.V     = Vsvd;
resultsPOD_box.Umean = Umean;
resultsPOD_box.Ndof  = Ndof;

resultsPOD_box.sing   = sing;
resultsPOD_box.energy = energy;

resultsPOD_box.u_true      = u_true;
resultsPOD_box.v_true      = v_true;
resultsPOD_box.w_true      = w_true;
resultsPOD_box.u_hat_ranks = u_hat_ranks;
resultsPOD_box.v_hat_ranks = v_hat_ranks;
resultsPOD_box.w_hat_ranks = w_hat_ranks;

resultsPOD_box.errRel_tPlot   = errRel_tPlot;
resultsPOD_box.mseFluc_tPlot  = mseFluc_tPlot;
resultsPOD_box.Ek_u_ranks     = Ek_u_ranks;
resultsPOD_box.Ek_uvw_ranks   = Ek_uvw_ranks;

resultsPOD_box.uMeanField = reshape(Umean(1:Nz*Nx),               Nz, Nx);
resultsPOD_box.vMeanField = reshape(Umean(Nz*Nx+1:2*Nz*Nx),       Nz, Nx);
resultsPOD_box.wMeanField = reshape(Umean(2*Nz*Nx+1:end),          Nz, Nx);

save(saveFile, "resultsPOD_box", "-v7.3");
fprintf("\nSaved POD results to:\n%s\n", saveFile);
