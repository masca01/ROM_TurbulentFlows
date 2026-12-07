%% ============================================================
% Inspect bestModel beta-VAE results on channelEdge data
%
% Purpose:
%   - Load bestModel_betaVAE_channelEdge.mat
%   - Load channelEdge dataset
%   - Reconstruct selected snapshots
%   - Plot TRUE / RECON / ERROR for u and v
%   - Compute global reconstruction errors
%
% Assumption:
%   Dataset variable U has size [Nt, Nx, Ny, 3] with components [u,v,w]
%   We use channels u=1 and v=2
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% -------------------- USER INPUTS --------------------
vaeFile = "bestModel_betaVAE_channelEdge_256x256_Nt4000_UVW_256x256_Nt4000_lat20_beta5em04_bs32_ep60_lr3em04.mat";

% Choose snapshots to visualize
tList = [1 10 50 100];

% Number of snapshots used for global metrics
nEvalMax = 200;

% If true, uses encoder mean only
useMeanLatent = true;

%% -------------------- Data location --------------------
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

edgeFolder = fullfile(dataFolder, 'CHANNEL_Turbulence');
edgeFiles  = dir(fullfile(edgeFolder, 'channelEdge*.mat'));

if isempty(edgeFiles)
    error('No file matching "channelEdge*.mat" was found in:\n%s', edgeFolder);
elseif numel(edgeFiles) == 1
    dataFile = fullfile(edgeFolder, edgeFiles(1).name);
else
    [~, idx] = sort({edgeFiles.name});
    edgeFiles = edgeFiles(idx);
    dataFile = fullfile(edgeFolder, edgeFiles(1).name);
    fprintf('Multiple channelEdge files found. Using: %s\n', edgeFiles(1).name);
end

fprintf('Using data file: %s\n', dataFile);

%% -------------------- Load VAE model --------------------
Sv = load(vaeFile);

fprintf('\nLoaded VAE file: %s\n', vaeFile);
fprintf('Fields in VAE file:\n');
disp(fieldnames(Sv));

% Encoder
if isfield(Sv,"bestEnc")
    enc = Sv.bestEnc;
elseif isfield(Sv,"enc")
    enc = Sv.enc;
else
    error("Encoder not found in %s.", vaeFile);
end

% Decoder
if isfield(Sv,"bestDec")
    dec = Sv.bestDec;
elseif isfield(Sv,"dec")
    dec = Sv.dec;
else
    error("Decoder not found in %s.", vaeFile);
end

% Normalization
if ~(isfield(Sv,"muC") && isfield(Sv,"stdC"))
    error("muC/stdC not found in %s.", vaeFile);
end
muC  = Sv.muC;
stdC = Sv.stdC;

fprintf('Size(muC):  %s\n', mat2str(size(muC)));
fprintf('Size(stdC): %s\n', mat2str(size(stdC)));

% Optional info
if isfield(Sv,'latentDim')
    fprintf('latentDim = %d\n', Sv.latentDim);
end
if isfield(Sv,'beta')
    fprintf('beta = %.6g\n', Sv.beta);
end
if isfield(Sv,'Nx')
    fprintf('Saved VAE Nx = %d\n', Sv.Nx);
end
if isfield(Sv,'Ny')
    fprintf('Saved VAE Ny = %d\n', Sv.Ny);
elseif isfield(Sv,'Nz')
    fprintf('Saved VAE Nz = %d (used as Ny)\n', Sv.Nz);
end

%% -------------------- Load dataset --------------------
Sd = load(dataFile);

fprintf('\nFields in dataset file:\n');
disp(fieldnames(Sd));

Tensor = getChannelEdgeTensor_uv(Sd);   % [2,Nx,Ny,Nt]

C   = size(Tensor,1);
Nx  = size(Tensor,2);
Ny  = size(Tensor,3);
Nt  = size(Tensor,4);

assert(C==2, 'Expected Tensor with 2 channels [u,v].');

fprintf('Tensor size = [%d, %d, %d, %d]\n', C, Nx, Ny, Nt);

% Data as [Nx,Ny,2,Nt]
Data = permute(Tensor, [2 3 1 4]);

% Mean fields
uMean = mean(Data(:,:,1,:), 4);
vMean = mean(Data(:,:,2,:), 4);

% Normalized data
DataN = Data;
for c = 1:2
    DataN(:,:,c,:) = (Data(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
end

%% -------------------- Check one forward pass --------------------
t0 = 1;
Xt = dlarray(single(DataN(:,:,:,t0)), "SSCB");

fprintf('\nTesting one forward pass at t=%d ...\n', t0);

try
    [muTest, logVarTest] = forward(enc, Xt);
    fprintf('Encoder returns two outputs.\n');
    fprintf('Size(mu)     = %s\n', mat2str(size(extractdata(muTest))));
    fprintf('Size(logVar) = %s\n', mat2str(size(extractdata(logVarTest))));
catch
    muTest = forward(enc, Xt);
    fprintf('Encoder returns one output.\n');
    fprintf('Size(mu) = %s\n', mat2str(size(extractdata(muTest))));
end

Ztest = muTest;
XrecTest = forward(dec, Ztest);
fprintf('Raw decoder output size = %s\n', mat2str(size(extractdata(XrecTest))));

XrecTest = centerCropSSCB(XrecTest, Nx, Ny);
fprintf('Cropped decoder output size = %s\n', mat2str(size(extractdata(XrecTest))));

%% -------------------- Global metrics --------------------
nEval = min(Nt, nEvalMax);
evalIdx = round(linspace(1, Nt, nEval));

fprintf('\nComputing metrics on %d snapshots...\n', numel(evalIdx));

[SSE_u, EN_u, SSE_uv, EN_uv] = deal(0);

for ii = 1:numel(evalIdx)
    t = evalIdx(ii);

    Xt = dlarray(single(DataN(:,:,:,t)), "SSCB");

    % Encode
    if useMeanLatent
        try
            [mu, ~] = forward(enc, Xt);
        catch
            mu = forward(enc, Xt);
        end
        Z = mu;
    else
        try
            [mu, logVar] = forward(enc, Xt);
            epsZ = randn(size(extractdata(mu)), 'like', extractdata(mu));
            epsZ = dlarray(epsZ);
            Z = mu + exp(0.5*logVar).*epsZ;
        catch
            Z = forward(enc, Xt);
        end
    end

    % Decode
    XrecN = forward(dec, Z);
    XrecN = centerCropSSCB(XrecN, Nx, Ny);
    XrecN = squeeze(gather(extractdata(XrecN)));   % Nx x Ny x 2

    % Back to physical space
    uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
    vRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

    uTrue = squeeze(Data(:,:,1,t));
    vTrue = squeeze(Data(:,:,2,t));

    % fluctuations
    uTrueP = uTrue - uMean;
    vTrueP = vTrue - vMean;
    uRecP  = uRec  - uMean;
    vRecP  = vRec  - vMean;

    du = uTrueP - uRecP;
    dv = vTrueP - vRecP;

    SSE_u  = SSE_u  + sum(du(:).^2);
    EN_u   = EN_u   + sum(uTrueP(:).^2);

    SSE_uv = SSE_uv + sum(du(:).^2) + sum(dv(:).^2);
    EN_uv  = EN_uv  + sum(uTrueP(:).^2) + sum(vTrueP(:).^2);
end

err_u  = SSE_u  / max(EN_u, 1e-12);
err_uv = SSE_uv / max(EN_uv, 1e-12);

Ek_u  = 100*(1 - err_u);
Ek_uv = 100*(1 - err_uv);

fprintf('\n=== beta-VAE global metrics ===\n');
fprintf('err_u  = %.6f\n', err_u);
fprintf('err_uv = %.6f\n', err_uv);
fprintf('Ek_u   = %.2f %%\n', Ek_u);
fprintf('Ek_uv  = %.2f %%\n', Ek_uv);

%% -------------------- Plot selected snapshots --------------------
tList = unique(max(1, min(Nt, round(tList(:)'))));

for it = 1:numel(tList)
    t = tList(it);

    [uRec, vRec, uTrue, vTrue, uErr, vErr] = reconstructAndCompare( ...
        enc, dec, DataN, Data, muC, stdC, Nx, Ny, t, useMeanLatent);

    % Field limits
    clim_u = [min(uTrue(:)) max(uTrue(:))];
    clim_v = [min(vTrue(:)) max(vTrue(:))];

    % Error norms
    relErrU = norm(uErr(:)) / max(norm(uTrue(:)),1e-12);
    relErrV = norm(vErr(:)) / max(norm(vTrue(:)),1e-12);

    fprintf('\nSnapshot t=%d\n', t);
    fprintf('Relative total-field error u = %.6f\n', relErrU);
    fprintf('Relative total-field error v = %.6f\n', relErrV);

    figure('Name', sprintf('beta-VAE snapshot t=%d', t), 'Color', 'w');
    tiledlayout(2,3, "Padding","compact", "TileSpacing","compact");

    % u row
    nexttile;
    imagesc(uTrue); axis image; colorbar;
    title(sprintf('u TRUE (t=%d)', t));
    clim(clim_u);

    nexttile;
    imagesc(uRec); axis image; colorbar;
    title('u RECON');
    clim(clim_u);

    nexttile;
    imagesc(uErr); axis image; colorbar;
    title(sprintf('u ERROR | rel=%.3e', relErrU));

    % v row
    nexttile;
    imagesc(vTrue); axis image; colorbar;
    title('v TRUE');
    clim(clim_v);

    nexttile;
    imagesc(vRec); axis image; colorbar;
    title('v RECON');
    clim(clim_v);

    nexttile;
    imagesc(vErr); axis image; colorbar;
    title(sprintf('v ERROR | rel=%.3e', relErrV));

    sgtitle(sprintf('bestModel beta-VAE reconstruction | t=%d', t));
end

%% -------------------- Compare channel choice: uv vs uw --------------------
% Useful if you suspect the wrong components were used in training.

fprintf('\nTesting whether the model may correspond better to [u,w] instead of [u,v] ...\n');

Tensor_uw = getChannelEdgeTensor_uw(Sd);   % [2,Nx,Ny,Nt]
Data_uw   = permute(Tensor_uw, [2 3 1 4]);

if size(Data_uw,1)==Nx && size(Data_uw,2)==Ny
    DataN_uw = Data_uw;
    for c = 1:2
        DataN_uw(:,:,c,:) = (Data_uw(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
    end

    evalIdx2 = evalIdx;
    [SSE_test, EN_test] = deal(0);

    for ii = 1:numel(evalIdx2)
        t = evalIdx2(ii);
        Xt = dlarray(single(DataN_uw(:,:,:,t)), "SSCB");

        try
            [mu, ~] = forward(enc, Xt);
        catch
            mu = forward(enc, Xt);
        end

        XrecN = forward(dec, mu);
        XrecN = centerCropSSCB(XrecN, Nx, Ny);
        XrecN = squeeze(gather(extractdata(XrecN)));

        Arec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
        Brec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

        Atrue = squeeze(Data_uw(:,:,1,t));
        Btrue = squeeze(Data_uw(:,:,2,t));

        dA = Atrue - Arec;
        dB = Btrue - Brec;

        SSE_test = SSE_test + sum(dA(:).^2) + sum(dB(:).^2);
        EN_test  = EN_test  + sum(Atrue(:).^2) + sum(Btrue(:).^2);
    end

    err_uw_total = SSE_test / max(EN_test,1e-12);
    fprintf('Total-field error assuming [u,w] pairing: %.6f\n', err_uw_total);
else
    fprintf('Skipped [u,w] test due to size mismatch.\n');
end

%% ========================== FUNCTIONS ==========================

function Tensor = getChannelEdgeTensor_uv(S)
% Output Tensor = [2,Nx,Ny,Nt] = [u; v]

if isfield(S,'U')
    A = S.U;
    if isnumeric(A) && ndims(A)==4 && size(A,4)==3
        Uu = A(:,:,:,1);
        Uv = A(:,:,:,2);

        Tensor = zeros(2, size(A,2), size(A,3), size(A,1), 'like', A);
        Tensor(1,:,:,:) = permute(Uu, [4 2 3 1]);
        Tensor(2,:,:,:) = permute(Uv, [4 2 3 1]);

        fprintf('Using S.U with size [Nt,Nx,Ny,3]; extracted u=1 and v=2.\n');
        return;
    end
end

if isfield(S,'u') && isfield(S,'v')
    Uu = S.u;
    Uv = S.v;
    if ndims(Uu)==3 && ndims(Uv)==3
        Tensor = zeros(2, size(Uu,2), size(Uu,3), size(Uu,1), 'like', Uu);
        Tensor(1,:,:,:) = permute(Uu, [4 2 3 1]);
        Tensor(2,:,:,:) = permute(Uv, [4 2 3 1]);
        return;
    end
end

error('Could not build [u,v] tensor from dataset.');
end

function Tensor = getChannelEdgeTensor_uw(S)
% Output Tensor = [2,Nx,Ny,Nt] = [u; w]

if isfield(S,'U')
    A = S.U;
    if isnumeric(A) && ndims(A)==4 && size(A,4)==3
        Uu = A(:,:,:,1);
        Uw = A(:,:,:,3);

        Tensor = zeros(2, size(A,2), size(A,3), size(A,1), 'like', A);
        Tensor(1,:,:,:) = permute(Uu, [4 2 3 1]);
        Tensor(2,:,:,:) = permute(Uw, [4 2 3 1]);
        return;
    end
end

if isfield(S,'u') && isfield(S,'w')
    Uu = S.u;
    Uw = S.w;
    if ndims(Uu)==3 && ndims(Uw)==3
        Tensor = zeros(2, size(Uu,2), size(Uu,3), size(Uu,1), 'like', Uu);
        Tensor(1,:,:,:) = permute(Uu, [4 2 3 1]);
        Tensor(2,:,:,:) = permute(Uw, [4 2 3 1]);
        return;
    end
end

error('Could not build [u,w] tensor from dataset.');
end

function [Arec, Brec, Atrue, Btrue, Aerr, Berr] = reconstructAndCompare( ...
    enc, dec, DataN, Data, muC, stdC, Nx, Ny, t, useMeanLatent)

Xt = dlarray(single(DataN(:,:,:,t)), "SSCB");

if useMeanLatent
    try
        [mu, ~] = forward(enc, Xt);
    catch
        mu = forward(enc, Xt);
    end
    Z = mu;
else
    try
        [mu, logVar] = forward(enc, Xt);
        epsZ = randn(size(extractdata(mu)), 'like', extractdata(mu));
        epsZ = dlarray(epsZ);
        Z = mu + exp(0.5*logVar).*epsZ;
    catch
        Z = forward(enc, Xt);
    end
end

XrecN = forward(dec, Z);
XrecN = centerCropSSCB(XrecN, Nx, Ny);
XrecN = squeeze(gather(extractdata(XrecN)));

Arec  = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
Brec  = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

Atrue = squeeze(Data(:,:,1,t));
Btrue = squeeze(Data(:,:,2,t));

Aerr = Arec - Atrue;
Berr = Brec - Btrue;
end

function Xc = centerCropSSCB(X, Nx, Ny)
% Center crop [H,W,C,B] -> [Nx,Ny,C,B]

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