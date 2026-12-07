% POD over FULL time domain

% Data:
%   Tensor: [2, Nx, Ny, Nt]
%   X,Y   : [Nx, Ny]
%
% Author: Valeri Mascarilla Guiu

clear; close all; clc;

%% ----------- Locate Data Folder (2 levels up) -----------
currentFile = mfilename('fullpath');     % full path to this .m file
codeFolder  = fileparts(currentFile);    % folder containing this script
root2Up = fileparts(fileparts(codeFolder));
dataFolder = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

%% ----------- Load Data -----------
load(fullfile(dataFolder, 'ModelFLOW', 'TensorRe160.mat')); % Tensor
load(fullfile(dataFolder, 'ModelFLOW', 'X.mat'));           % X
load(fullfile(dataFolder, 'ModelFLOW', 'Y.mat'));           % Y

Nx = size(Tensor,2);
Ny = size(Tensor,3);
Nt = size(Tensor,4);

fprintf('Tensor: %dx%dx%dx%d\n', size(Tensor,1), Nx, Ny, Nt);

%% -------------------- USER CHOICES --------------------
tStart = 1;
tEnd   = Nt;
Tw = tEnd - tStart + 1;

tPlot = 250;                        % snapshot to visualize
tPlot = min(max(tPlot, tStart), tEnd);
kPlot = tPlot - tStart + 1;

ranks = [1 2 3 4 5];               % ranks to compare
ranks = unique(ranks(ranks>=1), 'stable');

nLevels = 100;

% --- Ek evaluation set (for fair comparison to beta-VAE validation) ---
stride  = 1;                        % set 5 or 10 to speed up
evalIdx = tStart:stride:tEnd;

% Save file name (IMPORTANT: variable name will be POD)
saveFile = fullfile(codeFolder, "resultsPODRe160.mat");

%% -------------------- BUILD SNAPSHOT MATRIX --------------------
Ndof = 2*Nx*Ny;
U = zeros(Ndof, Tw);

for k = 1:Tw
    t = tStart + (k-1);
    u = squeeze(Tensor(1,:,:,t));
    v = squeeze(Tensor(2,:,:,t));
    U(:,k) = [u(:); v(:)];
end

% Mean subtract over FULL time window (POD of fluctuations)
Umean = mean(U, 2);
Uf = U - Umean;

%% -------------------- POD via economy SVD --------------------
[Phi, S, V] = svd(Uf, 'econ');

sing = diag(S);
energy = sing.^2 / sum(sing.^2);

figure('Name','POD Energy Spectrum','Color','w');
semilogy(energy, 'o-', 'LineWidth', 1.2); grid on
xlabel('Mode'); ylabel('Energy fraction (log)');
title('POD energy spectrum');

%% -------------------- TRUE FIELDS at tPlot --------------------
u_true = squeeze(Tensor(1,:,:,tPlot));
v_true = squeeze(Tensor(2,:,:,tPlot));

clim_u = [min(u_true(:)), max(u_true(:))];
clim_v = [min(v_true(:)), max(v_true(:))];

%% -------------------- Pre-allocate saved reconstructions at tPlot --------------------
nR = numel(ranks);
u_hat_ranks = zeros(Nx, Ny, nR);
v_hat_ranks = zeros(Nx, Ny, nR);

%% -------------------- FIGURE 1: u truth + ranks --------------------
nCols = min(2, nR+1);
nRows = ceil((nR+1)/nCols);

figure('Name','u: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(X, Y, u_true, nLevels, 'LineColor','none'); colorbar
axis equal tight
title(sprintf('u true, t=%d', tPlot)); xlabel('x'); ylabel('y');
clim(clim_u);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(kPlot,1:r)');  % Ndof x 1
    u_full = uf_hat + Umean;

    u_hat = reshape(u_full(1:Nx*Ny), Nx, Ny);
    v_hat = reshape(u_full(Nx*Ny+1:end), Nx, Ny);

    u_hat_ranks(:,:,i) = u_hat;
    v_hat_ranks(:,:,i) = v_hat;

    subplot(nRows, nCols, i+1);
    contourf(X, Y, u_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight
    title(sprintf('rank %d', r)); xlabel('x'); ylabel('y');
    clim(clim_u);
end
sgtitle(sprintf('u reconstructions at t=%d', tPlot));

%% -------------------- FIGURE 2: v truth + ranks --------------------
figure('Name','v: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(X, Y, v_true, nLevels, 'LineColor','none'); colorbar
axis equal tight
title(sprintf('v true, t=%d', tPlot)); xlabel('x'); ylabel('y');
clim(clim_v);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(kPlot,1:r)');  % Ndof x 1
    u_full = uf_hat + Umean;
    v_hat  = reshape(u_full(Nx*Ny+1:end), Nx, Ny);

    subplot(nRows, nCols, i+1);
    contourf(X, Y, v_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight
    title(sprintf('rank %d', r)); xlabel('x'); ylabel('y');
    clim(clim_v);
end
sgtitle(sprintf('v reconstructions at t=%d', tPlot));

%% -------------------- Error vs rank at tPlot (fluctuation vector) --------------------
uf_true = Uf(:,kPlot);

errRel_tPlot = zeros(nR,1);
mseFluc_tPlot = zeros(nR,1);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));
    uf_hat = Phi(:,1:r) * (S(1:r,1:r) * V(kPlot,1:r)');

    errRel_tPlot(i)  = norm(uf_true - uf_hat) / max(norm(uf_true), 1e-12);
    mseFluc_tPlot(i) = mean((uf_true - uf_hat).^2);
end

figure('Name','Relative reconstruction error vs rank','Color','w');
plot(ranks, errRel_tPlot, 'o-', 'LineWidth', 1.5); grid on
xlabel('Rank r'); ylabel('Relative error (fluctuation) at tPlot');
title(sprintf('POD reconstruction error at t=%d', tPlot));

%% -------------------- Ek metrics vs rank (paper-style, fluctuations) --------------------
Ek_u_ranks  = zeros(nR,1);
Ek_uv_ranks = zeros(nR,1);

uMeanField = reshape(Umean(1:Nx*Ny), Nx, Ny);
vMeanField = reshape(Umean(Nx*Ny+1:end), Nx, Ny);

kEval = evalIdx - tStart + 1;

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    SSE_u  = 0; EN_u  = 0;
    SSE_uv = 0; EN_uv = 0;

    for kk = 1:numel(kEval)
        k = kEval(kk);

        uf_t = Uf(:,k);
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

    Ek_u_ranks(i)  = (1 - SSE_u  / max(EN_u,  1e-12)) * 100;
    Ek_uv_ranks(i) = (1 - SSE_uv / max(EN_uv, 1e-12)) * 100;

    fprintf("Rank %d | Ek_u = %.2f%% | Ek_uv = %.2f%% (eval snapshots=%d)\n", ...
        ranks(i), Ek_u_ranks(i), Ek_uv_ranks(i), numel(kEval));
end

figure('Name','Ek vs rank (POD)','Color','w');
plot(ranks, Ek_u_ranks, 'o-', 'LineWidth', 1.5); hold on;
plot(ranks, Ek_uv_ranks,'s-', 'LineWidth', 1.5);
grid on; xlabel('Rank r'); ylabel('E_k (%)');
title(sprintf('POD energy reconstruction (fluctuations), eval stride=%d', stride));
legend('Ek_u (u'')','Ek_{uv} (u'',v'')','Location','best');

%% -------------------- SAVE RESULTS (AS resultsPOD STRUCT) --------------------
if true

    resultsPOD = struct();

    % Meta
    resultsPOD.Nx = Nx; resultsPOD.Ny = Ny; resultsPOD.Nt = Nt;
    resultsPOD.tStart = tStart; resultsPOD.tEnd = tEnd; resultsPOD.Tw = Tw;
    resultsPOD.tPlot = tPlot; resultsPOD.kPlot = kPlot;
    resultsPOD.ranks = ranks;
    resultsPOD.evalIdx = evalIdx;
    resultsPOD.stride = stride;

    % POD decomposition
    resultsPOD.Phi   = Phi;
    resultsPOD.S     = S;
    resultsPOD.V     = V;
    resultsPOD.Umean = Umean;
    resultsPOD.Ndof  = Ndof;

    % Spectrum
    resultsPOD.sing   = sing;
    resultsPOD.energy = energy;

    % Recon at tPlot (physical fields)
    resultsPOD.u_true = u_true;
    resultsPOD.v_true = v_true;
    resultsPOD.u_hat_ranks = u_hat_ranks;
    resultsPOD.v_hat_ranks = v_hat_ranks;

    % Errors/metrics
    resultsPOD.errRel_tPlot  = errRel_tPlot;
    resultsPOD.mseFluc_tPlot = mseFluc_tPlot;
    resultsPOD.Ek_u_ranks    = Ek_u_ranks;
    resultsPOD.Ek_uv_ranks   = Ek_uv_ranks;

    % Mean fields
    resultsPOD.uMeanField = uMeanField;
    resultsPOD.vMeanField = vMeanField;

    save(saveFile, "resultsPOD", "-v7.3");
    fprintf("\nSaved POD results to:\n%s\n", saveFile);

else
    fprintf("\nresultsPOD NOT saved (saveResults = false)\n");
end