%% ============================================================
% POD_CHANNEL_from_JHTDB_plane.m
%
% POD over FULL time domain + compare multiple reconstruction ranks
% Plot in-plane reconstructions (u and w) on x-z plane (NOT vorticity)
% + SAVE RESULTS (AS resultsPOD_channel STRUCT) for comparison with beta-VAE
%
% Input (from your JHTDB channel downloader):
%   Either:
%     UW : [Nt, Nz, Nx, 2]  single   (u,w)
%   or:
%     U  : [Nt, Nz, Nx, 3]  single   (u,v,w)
%   plus:
%     x_points [1xNx], z_points [1xNz], times [1xNt]
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% ----------- Locate Data Folder (2 levels up) -----------
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

%% ----------- Load CHANNEL plane data -----------
% Pick your file (recommended)
channelFolder = fullfile(dataFolder, 'CHANNEL_Turbulence');

[fileName, filePath] = uigetfile(fullfile(channelFolder,'CHANNEL.mat'), ...
    'Select CHANNEL turbulence MAT file (UW or U)');
if isequal(fileName,0)
    error('No file selected.');
end
inFile = fullfile(filePath, fileName);

S = load(inFile);
fprintf('Loaded: %s\n', inFile);

hasUW = isfield(S,'UW');
hasU  = isfield(S,'U');

if ~(hasUW || hasU)
    error('File must contain UW or U. Found fields: %s', strjoin(fieldnames(S),', '));
end

% Coordinates / time
if ~isfield(S,'x_points') || ~isfield(S,'z_points')
    error('File must contain x_points and z_points.');
end
x = S.x_points(:)';   % 1xNx
z = S.z_points(:)';   % 1xNz

if isfield(S,'times')
    times = S.times(:)';  % 1xNt
else
    times = 1:size(S.(hasUW*"UW"+hasU*"U"),1);
    times = times(:)';
end

% Choose components for POD (default: u and w in-plane)
if hasUW
    V = S.UW;                       % [Nt, Nz, Nx, 2] => (u,w)
    compNames = {'u','w'};
    iComp = [1 2];
elseif hasU
    V = S.U;                        % [Nt, Nz, Nx, 3] => (u,v,w)
    compNames = {'u','w'};
    iComp = [1 3];                  % use u and w (in-plane)
end

[Nt, Nz, Nx, ~] = size(V);
fprintf('Data: Nt=%d, Nz=%d, Nx=%d | Using comps: %s & %s\n', Nt, Nz, Nx, compNames{1}, compNames{2});

% Build mesh for plotting (Nz x Nx)
[Xg, Zg] = meshgrid(x, z);

%% -------------------- USER CHOICES --------------------
tStart = 1;
tEnd   = Nt;
Tw = tEnd - tStart + 1;

tPlot = min( round(0.5*Nt), Nt );   % snapshot to visualize
tPlot = min(max(tPlot, tStart), tEnd);
kPlot = tPlot - tStart + 1;

ranks = [1 10 20 32 75];         % ranks to compare
ranks = unique(ranks(ranks>=1), 'stable');

nLevels = 100;

% --- Ek evaluation set ---
stride  = 1;                         % increase to speed up
evalIdx = tStart:stride:tEnd;

% Save file name (IMPORTANT: variable name will be resultsPOD_channel)
saveFile = fullfile(codeFolder, "resultsPOD_channel.mat");

%% -------------------- BUILD SNAPSHOT MATRIX --------------------
% We store [u(:); w(:)] per snapshot => Ndof = 2*Nx*Nz
Ndof = 2*Nx*Nz;

U = zeros(Ndof, Tw, 'single');   % use single to reduce memory

for k = 1:Tw
    t = tStart + (k-1);

    % Extract u and w planes at time t: each is [Nz x Nx]
    if hasUW
        u = squeeze(V(t,:,:,1));
        w = squeeze(V(t,:,:,2));
    else
        u = squeeze(V(t,:,:,1));
        w = squeeze(V(t,:,:,3));
    end

    U(:,k) = [u(:); w(:)];
end

% Mean subtract over FULL time window (POD of fluctuations)
Umean = mean(U, 2);
Uf = U - Umean;

%% -------------------- POD via economy SVD --------------------
% Uf is [Ndof x Tw] (e.g., 131072 x 100) => OK for econ SVD
fprintf('\nComputing POD via econ SVD on Uf=[%d x %d]...\n', size(Uf,1), size(Uf,2));
[Phi, Ssvd, Vsvd] = svd(double(Uf), 'econ');  % use double for numerical stability
sing = diag(Ssvd);
energy = sing.^2 / sum(sing.^2);

figure('Name','POD Energy Spectrum','Color','w');
semilogy(energy, 'o-', 'LineWidth', 1.2); grid on
xlabel('Mode'); ylabel('Energy fraction (log)');
title('POD energy spectrum (channel x-z plane, in-plane comps)');

%% -------------------- TRUE FIELDS at tPlot --------------------
if hasUW
    u_true = squeeze(V(tPlot,:,:,1));
    w_true = squeeze(V(tPlot,:,:,2));
else
    u_true = squeeze(V(tPlot,:,:,1));
    w_true = squeeze(V(tPlot,:,:,3));
end

clim_u = [min(u_true(:)), max(u_true(:))];
clim_w = [min(w_true(:)), max(w_true(:))];

%% -------------------- Pre-allocate saved reconstructions at tPlot --------------------
nR = numel(ranks);
u_hat_ranks = zeros(Nz, Nx, nR, 'single');
w_hat_ranks = zeros(Nz, Nx, nR, 'single');

%% -------------------- FIGURE 1: u truth + ranks --------------------
nCols = min(2, nR+1);
nRows = ceil((nR+1)/nCols);

figure('Name','u: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(Xg, Zg, u_true, nLevels, 'LineColor','none'); colorbar
axis equal tight
title(sprintf('u true, tIndex=%d', tPlot)); xlabel('x'); ylabel('z');
clim(clim_u);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    % Reconstruct fluctuation vector at kPlot:
    % Uf ≈ Phi(:,1:r) * Ssvd(1:r,1:r) * Vsvd(:,1:r)'  (but we only need 1 snapshot)
    coeff = Ssvd(1:r,1:r) * Vsvd(kPlot,1:r)';          % [r x 1]
    uf_hat = Phi(:,1:r) * coeff;                       % [Ndof x 1]
    u_full = single(uf_hat) + Umean;                   % add mean back

    u_hat = reshape(u_full(1:Nx*Nz), Nz, Nx);
    w_hat = reshape(u_full(Nx*Nz+1:end), Nz, Nx);

    u_hat_ranks(:,:,i) = u_hat;
    w_hat_ranks(:,:,i) = w_hat;

    subplot(nRows, nCols, i+1);
    contourf(Xg, Zg, u_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight
    title(sprintf('rank %d', r)); xlabel('x'); ylabel('z');
    clim(clim_u);
end
sgtitle(sprintf('u reconstructions at tIndex=%d', tPlot));

%% -------------------- FIGURE 2: w truth + ranks --------------------
figure('Name','w: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(Xg, Zg, w_true, nLevels, 'LineColor','none'); colorbar
axis equal tight
title(sprintf('w true, tIndex=%d', tPlot)); xlabel('x'); ylabel('z');
clim(clim_w);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    coeff = Ssvd(1:r,1:r) * Vsvd(kPlot,1:r)';
    uf_hat = Phi(:,1:r) * coeff;
    u_full = single(uf_hat) + Umean;

    w_hat = reshape(u_full(Nx*Nz+1:end), Nz, Nx);

    subplot(nRows, nCols, i+1);
    contourf(Xg, Zg, w_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight
    title(sprintf('rank %d', r)); xlabel('x'); ylabel('z');
    clim(clim_w);
end
sgtitle(sprintf('w reconstructions at tIndex=%d', tPlot));

%% -------------------- Error vs rank at tPlot (fluctuation vector) --------------------
uf_true = double(Uf(:,kPlot));

errRel_tPlot = zeros(nR,1);
mseFluc_tPlot = zeros(nR,1);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));
    coeff = Ssvd(1:r,1:r) * Vsvd(kPlot,1:r)';
    uf_hat = Phi(:,1:r) * coeff;

    uf_hat = double(uf_hat);
    errRel_tPlot(i)  = norm(uf_true - uf_hat) / max(norm(uf_true), 1e-12);
    mseFluc_tPlot(i) = mean((uf_true - uf_hat).^2);
end

figure('Name','Relative reconstruction error vs rank','Color','w');
plot(ranks, errRel_tPlot, 'o-', 'LineWidth', 1.5); grid on
xlabel('Rank r'); ylabel('Relative error (fluctuation) at tPlot');
title(sprintf('POD reconstruction error at tIndex=%d', tPlot));

%% -------------------- Ek metrics vs rank (fluctuations) --------------------
Ek_u_ranks  = zeros(nR,1);
Ek_uw_ranks = zeros(nR,1);

kEval = evalIdx - tStart + 1;

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    SSE_u  = 0; EN_u  = 0;
    SSE_uw = 0; EN_uw = 0;

    for kk = 1:numel(kEval)
        k = kEval(kk);

        uf_t = double(Uf(:,k));
        coeff = Ssvd(1:r,1:r) * Vsvd(k,1:r)';
        uf_hat = double(Phi(:,1:r) * coeff);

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

    Ek_u_ranks(i)  = (1 - SSE_u  / max(EN_u,  1e-12)) * 100;
    Ek_uw_ranks(i) = (1 - SSE_uw / max(EN_uw, 1e-12)) * 100;

    fprintf("Rank %d | Ek_u = %.2f%% | Ek_uw = %.2f%% (eval snapshots=%d)\n", ...
        ranks(i), Ek_u_ranks(i), Ek_uw_ranks(i), numel(kEval));
end

figure('Name','Ek vs rank (POD)','Color','w');
plot(ranks, Ek_u_ranks,  'o-', 'LineWidth', 1.5); hold on;
plot(ranks, Ek_uw_ranks, 's-', 'LineWidth', 1.5);
grid on; xlabel('Rank r'); ylabel('E_k (%)');
title(sprintf('POD energy reconstruction (fluctuations), eval stride=%d', stride));
legend('Ek_u (u'')','Ek_{uw} (u'',w'')','Location','best');

%% -------------------- SAVE RESULTS (AS resultsPOD_channel STRUCT) --------------------
resultsPOD_channel = struct();

% Meta
resultsPOD_channel.dataset = dataset;
resultsPOD_channel.file = inFile;
resultsPOD_channel.Nx = Nx; resultsPOD_channel.Nz = Nz; resultsPOD_channel.Nt = Nt;
resultsPOD_channel.tStart = tStart; resultsPOD_channel.tEnd = tEnd; resultsPOD_channel.Tw = Tw;
resultsPOD_channel.tPlot = tPlot; resultsPOD_channel.kPlot = kPlot;
resultsPOD_channel.ranks = ranks;
resultsPOD_channel.evalIdx = evalIdx;
resultsPOD_channel.stride = stride;

resultsPOD_channel.x_points = x;
resultsPOD_channel.z_points = z;
resultsPOD_channel.times = times;

% POD decomposition
resultsPOD_channel.Phi   = Phi;
resultsPOD_channel.S     = Ssvd;
resultsPOD_channel.V     = Vsvd;
resultsPOD_channel.Umean = Umean;
resultsPOD_channel.Ndof  = Ndof;

% Spectrum
resultsPOD_channel.sing   = sing;
resultsPOD_channel.energy = energy;

% Recon at tPlot (physical fields)
resultsPOD_channel.u_true = u_true;
resultsPOD_channel.w_true = w_true;
resultsPOD_channel.u_hat_ranks = u_hat_ranks;
resultsPOD_channel.w_hat_ranks = w_hat_ranks;

% Errors/metrics
resultsPOD_channel.errRel_tPlot  = errRel_tPlot;
resultsPOD_channel.mseFluc_tPlot = mseFluc_tPlot;
resultsPOD_channel.Ek_u_ranks    = Ek_u_ranks;
resultsPOD_channel.Ek_uw_ranks   = Ek_uw_ranks;

save(saveFile, "resultsPOD_channel", "-v7.3");
fprintf("\nSaved POD results to:\n%s\n", saveFile);