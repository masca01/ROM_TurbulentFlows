%% ============================================================
% POD_CHANNEL_from_JHTDB_plane.m
%
% POD over FULL time domain + compare multiple reconstruction ranks
% Plot in-plane reconstructions (u and v) on x-y plane (NOT vorticity)
% + SAVE RESULTS (AS resultsPOD_channelEdge STRUCT) for comparison with beta-VAE
%
% Input (from your JHTDB channel downloader):
%   Either:
%     UV : [Nt, Ny, Nx, 2]  single   (u,v)
%   or:
%     U  : [Nt, Ny, Nx, 3]  single   (u,v,v)
%   plus:
%     x_points [1xNx], y_points [1xNy], times [1xNt]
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
    'Select CHANNEL turbulence MAT file (UV or U)');
if isequal(fileName,0)
    error('No file selected.');
end
inFile = fullfile(filePath, fileName);

S = load(inFile);
fprintf('Loaded: %s\n', inFile);

hasUV = isfield(S,'UV');
hasU  = isfield(S,'U');

if ~(hasUV || hasU)
    error('File must contain UV or U. Found fields: %s', strjoin(fieldnames(S),', '));
end

% Coordinates / time
if ~isfield(S,'x_points') || ~isfield(S,'y_points')
    error('File must contain x_points and y_points.');
end
x = S.x_points(:)';   % 1xNx
y = S.y_points(:)';   % 1xNy

if isfield(S,'times')
    times = S.times(:)';  % 1xNt
else
    times = 1:size(S.(hasUV*"UV"+hasU*"U"),1);
    times = times(:)';
end

% Choose components for POD (default: u and v in-plane)
if hasUV
    V = S.UV;                       % [Nt, Ny, Nx, 2] => (u,v)
    compNames = {'u','v'};
    iComp = [1 2];
elseif hasU
    V = S.U;                        % [Nt, Ny, Nx, 3] => (u,v,w)
    compNames = {'u','v'};
    iComp = [1 3];                  % use u and v (in-plane)
end

[Nt, Ny, Nx, ~] = size(V);
fprintf('Data: Nt=%d, Ny=%d, Nx=%d | Using comps: %s & %s\n', Nt, Ny, Nx, compNames{1}, compNames{2});

% Build mesh for plotting (Ny x Nx)
[Xg, Yg] = meshgrid(x, y);

%% -------------------- USER CHOICES --------------------
tStart = 1;
tEnd   = Nt;
Tv = tEnd - tStart + 1;

tPlot = min( round(0.5*Nt), Nt );   % snapshot to visualize
tPlot = min(max(tPlot, tStart), tEnd);
kPlot = tPlot - tStart + 1;

ranks = [1 10 20 32 75];         % ranks to compare
ranks = unique(ranks(ranks>=1), 'stable');

nLevels = 100;

% --- Ek evaluation set ---
stride  = 1;                         % increase to speed up
evalIdx = tStart:stride:tEnd;

% Save file name (IMPORTANT: variable name will be resultsPOD_channelEdge)
saveFile = fullfile(codeFolder, "resultsPOD_channelEdge.mat");

%% -------------------- BUILD SNAPSHOT MATRIX --------------------
% We store [u(:); v(:)] per snapshot => Ndof = 2*Nx*Ny
Ndof = 2*Nx*Ny;

U = zeros(Ndof, Tv, 'single');   % use single to reduce memory

for k = 1:Tv
    t = tStart + (k-1);

    % Extract u and v planes at time t: each is [Ny x Nx]
    if hasUV
        u = squeeze(V(t,:,:,1));
        v = squeeze(V(t,:,:,2));
    else
        u = squeeze(V(t,:,:,1));
        v = squeeze(V(t,:,:,3));
    end

    U(:,k) = [u(:); v(:)];
end

% Mean subtract over FULL time window (POD of fluctuations)
Umean = mean(U, 2);
Uf = U - Umean;

%% -------------------- POD via economy SVD --------------------
% Uf is [Ndof x Tv] (e.g., 131072 x 100) => OK for econ SVD
fprintf('\nComputing POD via econ SVD on Uf=[%d x %d]...\n', size(Uf,1), size(Uf,2));
[Phi, Ssvd, Vsvd] = svd(double(Uf), 'econ');  % use double for numerical stability
sing = diag(Ssvd);
energy = sing.^2 / sum(sing.^2);

figure('Name','POD Energy Spectrum','Color','w');
semilogy(energy, 'o-', 'LineWidth', 1.2); grid on
xlabel('Mode'); ylabel('Energy fraction (log)');
title('POD energy spectrum (channel x-y plane, in-plane comps)');

%% -------------------- TRUE FIELDS at tPlot --------------------
if hasUV
    u_true = squeeze(V(tPlot,:,:,1));
    v_true = squeeze(V(tPlot,:,:,2));
else
    u_true = squeeze(V(tPlot,:,:,1));
    v_true = squeeze(V(tPlot,:,:,3));
end

clim_u = [min(u_true(:)), max(u_true(:))];
clim_v = [min(v_true(:)), max(v_true(:))];

%% -------------------- Pre-allocate saved reconstructions at tPlot --------------------
nR = numel(ranks);
u_hat_ranks = zeros(Ny, Nx, nR, 'single');
v_hat_ranks = zeros(Ny, Nx, nR, 'single');

%% -------------------- FIGURE 1: u truth + ranks --------------------
nCols = min(2, nR+1);
nRows = ceil((nR+1)/nCols);

figure('Name','u: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(Xg, Yg, u_true, nLevels, 'LineColor','none'); colorbar
axis equal tight
title(sprintf('u true, tIndex=%d', tPlot)); xlabel('x'); ylabel('y');
clim(clim_u);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    % Reconstruct fluctuation vector at kPlot:
    % Uf ≈ Phi(:,1:r) * Ssvd(1:r,1:r) * Vsvd(:,1:r)'  (but we only need 1 snapshot)
    coeff = Ssvd(1:r,1:r) * Vsvd(kPlot,1:r)';          % [r x 1]
    uf_hat = Phi(:,1:r) * coeff;                       % [Ndof x 1]
    u_full = single(uf_hat) + Umean;                   % add mean back

    u_hat = reshape(u_full(1:Nx*Ny), Ny, Nx);
    v_hat = reshape(u_full(Nx*Ny+1:end), Ny, Nx);

    u_hat_ranks(:,:,i) = u_hat;
    v_hat_ranks(:,:,i) = v_hat;

    subplot(nRows, nCols, i+1);
    contourf(Xg, Yg, u_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight
    title(sprintf('rank %d', r)); xlabel('x'); ylabel('y');
    clim(clim_u);
end
sgtitle(sprintf('u reconstructions at tIndex=%d', tPlot));

%% -------------------- FIGURE 2: v truth + ranks --------------------
figure('Name','v: Truth vs POD rank reconstructions','Color','w');
subplot(nRows, nCols, 1);
contourf(Xg, Yg, v_true, nLevels, 'LineColor','none'); colorbar
axis equal tight
title(sprintf('v true, tIndex=%d', tPlot)); xlabel('x'); ylabel('y');
clim(clim_v);

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    coeff = Ssvd(1:r,1:r) * Vsvd(kPlot,1:r)';
    uf_hat = Phi(:,1:r) * coeff;
    u_full = single(uf_hat) + Umean;

    v_hat = reshape(u_full(Nx*Ny+1:end), Ny, Nx);

    subplot(nRows, nCols, i+1);
    contourf(Xg, Yg, v_hat, nLevels, 'LineColor','none'); colorbar
    axis equal tight
    title(sprintf('rank %d', r)); xlabel('x'); ylabel('y');
    clim(clim_v);
end
sgtitle(sprintf('v reconstructions at tIndex=%d', tPlot));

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
Ek_uv_ranks = zeros(nR,1);

kEval = evalIdx - tStart + 1;

for i = 1:nR
    r = min(ranks(i), size(Phi,2));

    SSE_u  = 0; EN_u  = 0;
    SSE_uv = 0; EN_uv = 0;

    for kk = 1:numel(kEval)
        k = kEval(kk);

        uf_t = double(Uf(:,k));
        coeff = Ssvd(1:r,1:r) * Vsvd(k,1:r)';
        uf_hat = double(Phi(:,1:r) * coeff);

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
plot(ranks, Ek_u_ranks,  'o-', 'LineWidth', 1.5); hold on;
plot(ranks, Ek_uv_ranks, 's-', 'LineWidth', 1.5);
grid on; xlabel('Rank r'); ylabel('E_k (%)');
title(sprintf('POD energy reconstruction (fluctuations), eval stride=%d', stride));
legend('Ek_u (u'')','Ek_{uv} (u'',v'')','Location','best');

%% -------------------- SAVE RESULTS (AS resultsPOD_channelEdge STRUCT) --------------------
resultsPOD_channelEdge = struct();

% Meta
resultsPOD_channelEdge.dataset = dataset;
resultsPOD_channelEdge.file = inFile;
resultsPOD_channelEdge.Nx = Nx; resultsPOD_channelEdge.Ny = Ny; resultsPOD_channelEdge.Nt = Nt;
resultsPOD_channelEdge.tStart = tStart; resultsPOD_channelEdge.tEnd = tEnd; resultsPOD_channelEdge.Tv = Tv;
resultsPOD_channelEdge.tPlot = tPlot; resultsPOD_channelEdge.kPlot = kPlot;
resultsPOD_channelEdge.ranks = ranks;
resultsPOD_channelEdge.evalIdx = evalIdx;
resultsPOD_channelEdge.stride = stride;

resultsPOD_channelEdge.x_points = x;
resultsPOD_channelEdge.y_points = y;
resultsPOD_channelEdge.times = times;

% POD decomposition
resultsPOD_channelEdge.Phi   = Phi;
resultsPOD_channelEdge.S     = Ssvd;
resultsPOD_channelEdge.V     = Vsvd;
resultsPOD_channelEdge.Umean = Umean;
resultsPOD_channelEdge.Ndof  = Ndof;

% Spectrum
resultsPOD_channelEdge.sing   = sing;
resultsPOD_channelEdge.energy = energy;

% Recon at tPlot (physical fields)
resultsPOD_channelEdge.u_true = u_true;
resultsPOD_channelEdge.v_true = v_true;
resultsPOD_channelEdge.u_hat_ranks = u_hat_ranks;
resultsPOD_channelEdge.v_hat_ranks = v_hat_ranks;

% Errors/metrics
resultsPOD_channelEdge.errRel_tPlot  = errRel_tPlot;
resultsPOD_channelEdge.mseFluc_tPlot = mseFluc_tPlot;
resultsPOD_channelEdge.Ek_u_ranks    = Ek_u_ranks;
resultsPOD_channelEdge.Ek_uv_ranks   = Ek_uv_ranks;

save(saveFile, "resultsPOD_channelEdge", "-v7.3");
fprintf("\nSaved POD results to:\n%s\n", saveFile);