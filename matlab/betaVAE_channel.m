%% ============================================================
% beta-VAE for CHANNEL FLOW x-z plane
%
% Input:
%   Either:
%     UW : [Nt, Nz, Nx, 2]  single   (u,w)
%   or:
%     U  : [Nt, Nz, Nx, 3]  single   (u,v,w)
%   plus:
%     x_points [1xNx], z_points [1xNz], times [1xNt]   (optional times)
%
% Output:
%   bestModel_betaVAE_channel.mat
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
channelFolder = fullfile(dataFolder, 'CHANNEL_Turbulence');

[fileName, filePath] = uigetfile(fullfile(channelFolder,'*.mat'), ...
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
x = S.x_points(:)';
z = S.z_points(:)';

if isfield(S,'times')
    times = S.times(:)';
else
    if hasUW
        times = 1:size(S.UW,1);
    else
        times = 1:size(S.U,1);
    end
    times = times(:)';
end

% Choose components for beta-VAE: u and w
if hasUW
    V = S.UW;                 % [Nt, Nz, Nx, 2] => (u,w)
    compNames = {'u','w'};
else
    V = S.U;                  % [Nt, Nz, Nx, 3] => (u,v,w)
    compNames = {'u','w'};
end

[Nt, Nz, Nx, ~] = size(V);
C = 2;

fprintf('CHANNEL data: Nt=%d, Nz=%d, Nx=%d | Using comps: %s & %s\n', ...
    Nt, Nz, Nx, compNames{1}, compNames{2});

%% -------------------- Hyperparameters --------------------
latentDim   = 20;
beta        = 5e-4;
batchSize   = 32;
numEpochs   = 300;
learnRate   = 3e-4;

% Train/Val split
valFrac = 0.15;
rngSeed = 7;

% Validation every Nt/10 epochs (at least 1)
validateEveryEp = max(1, round(numEpochs/10));

% Save best model
saveBestModel = true;
[~, baseName, ~] = fileparts(inFile);

betaStr = strrep(sprintf('%.0e', beta), '-', 'm');
lrStr   = strrep(sprintf('%.0e', learnRate), '-', 'm');

bestModelFile = sprintf( ...
    "bestModel_betaVAE_%s_%dx%d_Nt%d_lat%d_beta%s_bs%d_ep%d_lr%s.mat", ...
    baseName, Nz, Nx, Nt, latentDim, betaStr, batchSize, numEpochs, lrStr);

%% -------------------- Prepare data --------------------
% Build Tensor_channel as [2, Nz, Nx, Nt] using u and w
Tensor_channel = zeros(2, Nz, Nx, Nt, 'single');

for t = 1:Nt
    if hasUW
        u = squeeze(V(t,:,:,1));   % [Nz x Nx]
        w = squeeze(V(t,:,:,2));   % [Nz x Nx]
    else
        u = squeeze(V(t,:,:,1));   % [Nz x Nx]
        w = squeeze(V(t,:,:,3));   % [Nz x Nx]
    end

    Tensor_channel(1,:,:,t) = single(u);
    Tensor_channel(2,:,:,t) = single(w);
end

% Convert Tensor_channel [2,Nz,Nx,Nt] -> Data [Nz,Nx,2,Nt]
Data = permute(Tensor_channel, [2 3 1 4]);  % Nz x Nx x 2 x Nt

% --- Fluctuating component (paper-style, needed for Ek) ---
uMean = mean(Data(:,:,1,:), 4);
wMean = mean(Data(:,:,2,:), 4);

DataFluc = Data;
DataFluc(:,:,1,:) = Data(:,:,1,:) - uMean;
DataFluc(:,:,2,:) = Data(:,:,2,:) - wMean;

% --- Normalize per channel (global over space+time) ---
muC  = zeros(1,1,C, 'like', Data);
stdC = zeros(1,1,C, 'like', Data);

for c = 1:C
    vtmp = Data(:,:,c,:);
    vtmp = vtmp(:);
    muC(1,1,c)  = mean(vtmp, "omitnan");
    stdC(1,1,c) = std(vtmp,  "omitnan");
end
stdC(stdC < 1e-12) = 1;

DataN = Data;
for c = 1:C
    DataN(:,:,c,:) = (Data(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
end

%% -------------------- Train/Val split --------------------
rng(rngSeed);
idxAll = randperm(Nt);

nVal   = max(1, round(valFrac * Nt));
valIdx = idxAll(1:nVal);
trIdx  = idxAll(nVal+1:end);

DataN_tr    = DataN(:,:,:,trIdx);
DataN_va    = DataN(:,:,:,valIdx);
DataFluc_va = DataFluc(:,:,:,valIdx);

fprintf("\n========== TRAIN/VAL SPLIT (CHANNEL) ==========\n");
fprintf("Seed: %d | Number of snapshots = %d\n", rngSeed, Nt);
fprintf("Train: %d | Val: %d\n", numel(trIdx), numel(valIdx));
fprintf("Validation frequency: every %d epochs\n", validateEveryEp);
fprintf("===============================================\n\n");

%% -------------------- Datastores + minibatchqueues --------------------
dsTr = arrayDatastore(DataN_tr, "IterationDimension", 4);
dsVa = arrayDatastore(DataN_va, "IterationDimension", 4);

mbqTr = minibatchqueue(dsTr, ...
    "MiniBatchSize", batchSize, ...
    "MiniBatchFcn", @(x) dlarray(single(cat(4, x{:})), "SSCB"), ...
    "MiniBatchFormat", "SSCB");

mbqVa = minibatchqueue(dsVa, ...
    "MiniBatchSize", batchSize, ...
    "MiniBatchFcn", @(x) dlarray(single(cat(4, x{:})), "SSCB"), ...
    "MiniBatchFormat", "SSCB");

itersPerEpoch = ceil(numel(trIdx) / batchSize);
totalIters    = numEpochs * itersPerEpoch;

%% ----------- Training/Validation history -----------
trainLossHist  = NaN(numEpochs,1);
trainReconHist = NaN(numEpochs,1);
trainKLHist    = NaN(numEpochs,1);

valIterHist    = NaN(numEpochs,1);
valLossHist    = NaN(numEpochs,1);
valReconHist   = NaN(numEpochs,1);
valKLHist      = NaN(numEpochs,1);

valErrUHist    = NaN(numEpochs,1);
valErrUWHist   = NaN(numEpochs,1);

valEkUHist     = NaN(numEpochs,1);
valEkUWHist    = NaN(numEpochs,1);
valDetRHist    = NaN(numEpochs,1);

%% -------------------- Build Encoder/Decoder --------------------
[encoderLG, decoderLG] = buildBetaVAE_Channel(Nz, Nx, C, latentDim);

enc = dlnetwork(encoderLG);
dec = dlnetwork(decoderLG);

% Adam state
avgGradEnc = []; avgSqGradEnc = [];
avgGradDec = []; avgSqGradDec = [];

%% -------------------- Training start message --------------------
fprintf("========== TRAINING STARTS (CHANNEL) ==========\n");
fprintf("Nz=%d Nx=%d C=%d | latentDim=%d | beta=%.4g | LR=%.1e\n", ...
    Nz, Nx, C, latentDim, beta, learnRate);
fprintf("batchSize=%d | numEpochs=%d | iters/epoch=%d | total iters=%d\n", ...
    batchSize, numEpochs, itersPerEpoch, totalIters);
fprintf("Best model file: %s\n", bestModelFile);
fprintf("==============================================\n\n");

%% -------------------- Train loop + validation + checkpoint --------------------
iteration   = 0;
bestValLoss = inf;
bestEnc = enc;
bestDec = dec;

for epoch = 1:numEpochs
    reset(mbqTr);

    sumLossTrain  = 0;
    sumReconTrain = 0;
    sumKLTrain    = 0;
    nTrainBatches = 0;

    while hasdata(mbqTr)
        iteration = iteration + 1;
        nTrainBatches = nTrainBatches + 1;

        Xbatch = next(mbqTr);

        [loss, gradEnc, gradDec, reconLoss, klLoss] = dlfeval( ...
            @modelGradientsChannel, enc, dec, Xbatch, beta, Nz, Nx);

        % Accumulate epoch averages
        sumLossTrain  = sumLossTrain  + double(gather(extractdata(loss)));
        sumReconTrain = sumReconTrain + double(gather(extractdata(reconLoss)));
        sumKLTrain    = sumKLTrain    + double(gather(extractdata(klLoss)));

        % Update
        [enc, avgGradEnc, avgSqGradEnc] = adamupdate(enc, gradEnc, avgGradEnc, avgSqGradEnc, iteration, learnRate);
        [dec, avgGradDec, avgSqGradDec] = adamupdate(dec, gradDec, avgGradDec, avgSqGradDec, iteration, learnRate);
    end

    % Epoch-averaged training metrics
    epochLoss  = sumLossTrain  / max(1, nTrainBatches);
    epochRecon = sumReconTrain / max(1, nTrainBatches);
    epochKL    = sumKLTrain    / max(1, nTrainBatches);

    trainLossHist(epoch)  = epochLoss;
    trainReconHist(epoch) = epochRecon;
    trainKLHist(epoch)    = epochKL;

    % Single print per epoch
    progress = 100 * iteration / totalIters;
    fprintf("Epoch %3d/%d | Iter %6d/%d (%.1f%%) | Loss %.6f | Recon %.6f | KL %.6f | beta %.4g\n", ...
        epoch, numEpochs, iteration, totalIters, progress, ...
        epochLoss, epochRecon, epochKL, beta);

    %% ---------------- Validation every Nt/10 epochs ----------------
    if mod(epoch, validateEveryEp) == 0 || epoch == numEpochs

        [valLoss, valRecon, valKL] = computeValidationLossChannel(enc, dec, mbqVa, beta, Nz, Nx);
        [valErr_u, valErr_uw] = computeErrChannel(enc, dec, DataN_va, DataFluc_va, muC, stdC, uMean, wMean, Nz, Nx);
        [valEk_u, valEk_uw] = computeEkChannel(enc, dec, DataN_va, DataFluc_va, muC, stdC, uMean, wMean, Nz, Nx);
        valDetR = computeDetRChannel(enc, DataN_va, latentDim);

        valIterHist(epoch)  = iteration;
        valLossHist(epoch)  = valLoss;
        valReconHist(epoch) = valRecon;
        valKLHist(epoch)    = valKL;

        valErrUHist(epoch)  = valErr_u;
        valErrUWHist(epoch) = valErr_uw;

        valEkUHist(epoch)   = valEk_u;
        valEkUWHist(epoch)  = valEk_uw;
        valDetRHist(epoch)  = valDetR;

        fprintf(">>> VALIDATION epoch %d | ValLoss %.6f | ValRecon %.6f | ValKL %.6f | Err_u %.6f | Err_uw %.6f | Ek_u %.2f%% | Ek_uw %.2f%% | detR %.6e\n", ...
            epoch, valLoss, valRecon, valKL, valErr_u, valErr_uw, valEk_u, valEk_uw, valDetR);

        if saveBestModel && valLoss < bestValLoss
            bestValLoss = valLoss;
            bestEnc = enc;
            bestDec = dec;

            save(bestModelFile, ...
                "bestEnc","bestDec","muC","stdC","Nx","Nz","latentDim","beta", ...
                "valIdx","trIdx","rngSeed","x","z","times","inFile","-v7.3");
        end
    end
end

fprintf("========== TRAINING ENDS (CHANNEL) ==========\n");
fprintf("Total iterations: %d\n", iteration);
fprintf("Best val loss: %.6f\n", bestValLoss);
fprintf("============================================\n\n");

%% ================= LEARNING CURVES =================
epochs = 1:numEpochs;

figure;
plot(epochs, trainReconHist, 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Train recon MSE (normalized)");
title("Training reconstruction error vs epoch - CHANNEL");
grid on;

figure;
plot(epochs, trainLossHist, 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Train total loss");
title("Training total loss vs epoch - CHANNEL");
grid on;

figure;
plot(epochs, trainKLHist, 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Train KL");
title("Training KL vs epoch - CHANNEL");
grid on;

validEpochs = find(~isnan(valIterHist));

figure;
plot(validEpochs, valReconHist(validEpochs), 'o-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Val recon MSE (normalized)");
title("Validation reconstruction error vs epoch - CHANNEL");
grid on;

figure;
plot(validEpochs, valErrUHist(validEpochs), 'o-', 'LineWidth', 1.5); hold on;
plot(validEpochs, valErrUWHist(validEpochs), 's-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Validation error (SSE/EN)");
title("Validation error vs epoch - CHANNEL");
legend("Err_u","Err_{uw}","Location","best");
grid on;

figure;
plot(validEpochs, valEkUHist(validEpochs), 'o-', 'LineWidth', 1.5); hold on;
plot(validEpochs, valEkUWHist(validEpochs), 's-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Validation kinetic energy reconstruction (%)");
title("Validation kinetic energy vs epoch - CHANNEL");
legend("Ek_u","Ek_{uw}","Location","best");
grid on;

figure;
plot(validEpochs, valDetRHist(validEpochs), 'o-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("det(R) * 100");
title("Validation determinant vs epoch - CHANNEL");
grid on;

%% -------------------- Final reconstruction of one VAL snapshot --------------------
if saveBestModel
    encFinal = bestEnc;
    decFinal = bestDec;
else
    encFinal = enc;
    decFinal = dec;
end

rng(rngSeed+1);
kVal = valIdx(randi(numel(valIdx)));

X0 = dlarray(single(DataN(:,:,:,kVal)), "SSCB");
mu0 = forward(encFinal, X0);
XrecN = forward(decFinal, mu0);
XrecN = centerCropSSCB(XrecN, Nz, Nx);

XrecN_num = squeeze(gather(extractdata(XrecN))); % Nz x Nx x 2
Xtrue     = squeeze(Data(:,:,:,kVal));

uRec = XrecN_num(:,:,1) * stdC(1,1,1) + muC(1,1,1);
wRec = XrecN_num(:,:,2) * stdC(1,1,2) + muC(1,1,2);

figure; tiledlayout(2,3,"Padding","compact","TileSpacing","compact");
nexttile; imagesc(Xtrue(:,:,1)); axis image; colorbar; title("u true (VAL) channel");
nexttile; imagesc(uRec);         axis image; colorbar; title("u recon (VAL) channel");
nexttile; imagesc(uRec - Xtrue(:,:,1)); axis image; colorbar; title("u error (VAL) channel");

nexttile; imagesc(Xtrue(:,:,2)); axis image; colorbar; title("w true (VAL) channel");
nexttile; imagesc(wRec);         axis image; colorbar; title("w recon (VAL) channel");
nexttile; imagesc(wRec - Xtrue(:,:,2)); axis image; colorbar; title("w error (VAL) channel");

sgtitle(sprintf("Final VAL reconstruction CHANNEL (k=%d)", kVal));

%% ========================== FUNCTIONS ==========================

function [loss, gradEnc, gradDec, reconLoss, klLoss] = modelGradientsChannel(enc, dec, X, beta, Nz, Nx)
[mu, logVar] = forward(enc, X);

% Optional stabilization clamp
logVar = max(min(logVar, 10), -10);

eps   = randn(size(mu), "like", mu);
sigma = exp(0.5 * logVar);
Z     = mu + sigma .* eps;

Xhat = forward(dec, Z);
Xhat = centerCropSSCB(Xhat, Nz, Nx);

diff = Xhat - X;
reconLoss = mean(diff.^2, "all");

klPerSample = 0.5 * sum(exp(logVar) + mu.^2 - 1 - logVar, 1);
klLoss = mean(klPerSample);

loss = reconLoss + beta * klLoss;

gradEnc = dlgradient(loss, enc.Learnables);
gradDec = dlgradient(loss, dec.Learnables);
end

function [valLoss, valRecon, valKL] = computeValidationLossChannel(enc, dec, mbqVa, beta, Nz, Nx)
reset(mbqVa);
sumL=0; sumR=0; sumK=0; nb=0;

while hasdata(mbqVa)
    nb = nb + 1;
    X = next(mbqVa);
    [L, R, K] = dlfeval(@valForwardLossChannel, enc, dec, X, beta, Nz, Nx);
    sumL = sumL + double(gather(extractdata(L)));
    sumR = sumR + double(gather(extractdata(R)));
    sumK = sumK + double(gather(extractdata(K)));
end

valLoss  = sumL / max(1,nb);
valRecon = sumR / max(1,nb);
valKL    = sumK / max(1,nb);
end

function [loss, reconLoss, klLoss] = valForwardLossChannel(enc, dec, X, beta, Nz, Nx)
[mu, logVar] = forward(enc, X);
logVar = max(min(logVar, 10), -10);

Z = mu;

Xhat = forward(dec, Z);
Xhat = centerCropSSCB(Xhat, Nz, Nx);

diff = Xhat - X;
reconLoss = mean(diff.^2, "all");

klPerSample = 0.5 * sum(exp(logVar) + mu.^2 - 1 - logVar, 1);
klLoss = mean(klPerSample);

loss = reconLoss + beta * klLoss;
end

function [err_u, err_uw] = computeErrChannel(enc, dec, DataN_set, DataFluc_set, muC, stdC, uMean, wMean, Nz, Nx)
NtSet = size(DataN_set,4);

num_u  = 0; den_u  = 0;
num_uw = 0; den_uw = 0;

for t = 1:NtSet
    Xt = dlarray(single(DataN_set(:,:,:,t)), "SSCB");
    [mu, ~] = forward(enc, Xt);

    XrecN = forward(dec, mu);
    XrecN = centerCropSSCB(XrecN, Nz, Nx);
    XrecN = squeeze(gather(extractdata(XrecN)));

    uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
    wRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

    uRecP = uRec - uMean;
    wRecP = wRec - wMean;

    uTrueP = squeeze(DataFluc_set(:,:,1,t));
    wTrueP = squeeze(DataFluc_set(:,:,2,t));

    du = uTrueP - uRecP;
    dw = wTrueP - wRecP;

    num_u  = num_u  + sum(du(:).^2);
    den_u  = den_u  + sum(uTrueP(:).^2);

    num_uw = num_uw + sum(du(:).^2) + sum(dw(:).^2);
    den_uw = den_uw + sum(uTrueP(:).^2) + sum(wTrueP(:).^2);
end

err_u  = num_u  / max(den_u,  1e-12);
err_uw = num_uw / max(den_uw, 1e-12);
end

function detR = computeDetRChannel(enc, DataN_set, latentDim)
NtSet = size(DataN_set,4);
Z = zeros(latentDim, NtSet, 'single');

for t = 1:NtSet
    Xt = dlarray(single(DataN_set(:,:,:,t)), "SSCB");
    mu = forward(enc, Xt);
    Z(:,t) = gather(extractdata(mu));
end

C = cov(Z.');
D = sqrt(diag(C));
R = C ./ (D*D.');
R(1:latentDim+1:end) = 1;

detR = det(R) * 100;
end

function [Ek_u, Ek_uw] = computeEkChannel(enc, dec, DataN_set, DataFluc_set, muC, stdC, uMean, wMean, Nz, Nx)
[err_u, err_uw] = computeErrChannel(enc, dec, DataN_set, DataFluc_set, muC, stdC, uMean, wMean, Nz, Nx);
Ek_u  = (1 - err_u)  * 100;
Ek_uw = (1 - err_uw) * 100;
end

function Xc = centerCropSSCB(X, Nz, Nx)
sz = size(X);
H = sz(1); W = sz(2);

if H == Nz && W == Nx
    Xc = X; return;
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

function [encLG, decLG] = buildBetaVAE_Channel(Nz, Nx, C, latentDim)
% ------------------------------------------------------------
% Deeper convolutional architecture for channel flow
% 5 stride-2 downsamples
% ------------------------------------------------------------

Hz1 = ceil(Nz/2); Hx1 = ceil(Nx/2);
Hz2 = ceil(Hz1/2); Hx2 = ceil(Hx1/2);
Hz3 = ceil(Hz2/2); Hx3 = ceil(Hx2/2);
Hz4 = ceil(Hz3/2); Hx4 = ceil(Hx3/2);
Hz5 = ceil(Hz4/2); Hx5 = ceil(Hx4/2);

%% ---------------- Encoder ----------------
encLG = layerGraph([
    imageInputLayer([Nz Nx C], "Normalization","none", "Name","in")

    convolution2dLayer(3, 8,   "Padding","same", "Stride",2, "Name","conv1")
    reluLayer("Name","relu1")

    convolution2dLayer(3, 16,  "Padding","same", "Stride",2, "Name","conv2")
    reluLayer("Name","relu2")

    convolution2dLayer(3, 32,  "Padding","same", "Stride",2, "Name","conv3")
    reluLayer("Name","relu3")

    convolution2dLayer(3, 64,  "Padding","same", "Stride",2, "Name","conv4")
    reluLayer("Name","relu4")

    convolution2dLayer(3, 128, "Padding","same", "Stride",2, "Name","conv5")
    reluLayer("Name","relu5")

    fullyConnectedLayer(256, "Name","fc1")
    reluLayer("Name","relu_fc")
]);

muHead = fullyConnectedLayer(latentDim, "Name","mu");
lvHead = fullyConnectedLayer(latentDim, "Name","logvar");

encLG = addLayers(encLG, muHead);
encLG = addLayers(encLG, lvHead);
encLG = connectLayers(encLG, "relu_fc", "mu");
encLG = connectLayers(encLG, "relu_fc", "logvar");

%% ---------------- Decoder ----------------
reshapeFcn = @(x) dlarray(reshape(x, Hz5, Hx5, 128, []), "SSCB");

decLayers = [
    featureInputLayer(latentDim, "Name","z")

    fullyConnectedLayer(Hz5*Hx5*128, "Name","fc1")
    reluLayer("Name","relu_fc")

    functionLayer(reshapeFcn, "Name","reshape", "Formattable", true)

    transposedConv2dLayer(3, 64, "Stride",2, "Cropping","same", "Name","tconv1")
    reluLayer("Name","relu1")

    transposedConv2dLayer(3, 32, "Stride",2, "Cropping","same", "Name","tconv2")
    reluLayer("Name","relu2")

    transposedConv2dLayer(3, 16, "Stride",2, "Cropping","same", "Name","tconv3")
    reluLayer("Name","relu3")

    transposedConv2dLayer(3, 8,  "Stride",2, "Cropping","same", "Name","tconv4")
    reluLayer("Name","relu4")

    transposedConv2dLayer(3, 8,  "Stride",2, "Cropping","same", "Name","tconv5")
    reluLayer("Name","relu5")

    convolution2dLayer(3, C, "Padding","same", "Name","out")
];

decLG = layerGraph(decLayers);
end