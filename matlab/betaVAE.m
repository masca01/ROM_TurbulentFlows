%% ============================================================
% beta-VAE for CYLINDER FLOW
%
% Input:
%   Tensor.mat  -> Tensor [2,Nx,Ny,Nt]
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% ----------- Locate Data Folder -----------
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

%% ----------- Load Data -----------
inFile = fullfile(dataFolder, 'ModelFLOW', 'TensorRe160.mat');
S = load(inFile);   % loads Tensor
if ~isfield(S,'Tensor')
    error('Tensor not found in %s', inFile);
end
Tensor = S.Tensor;

% Optional grids
x = [];
y = [];
xFile = fullfile(dataFolder, 'ModelFLOW', 'X.mat');
yFile = fullfile(dataFolder, 'ModelFLOW', 'Y.mat');

if exist(xFile, 'file')
    SX = load(xFile);
    fnx = fieldnames(SX);
    if ~isempty(fnx), x = SX.(fnx{1}); end
end

if exist(yFile, 'file')
    SY = load(yFile);
    fny = fieldnames(SY);
    if ~isempty(fny), y = SY.(fny{1}); end
end

% Infer sizes
C  = size(Tensor,1);     % should be 2
Nx = size(Tensor,2);
Ny = size(Tensor,3);
Nt = size(Tensor,4);

assert(C==2, "Expected Tensor size [2,Nx,Ny,Nt]. Got C=%d", C);
fprintf("Loaded Tensor: [%d, %d, %d, %d]\n", C, Nx, Ny, Nt);

%% -------------------- Hyperparameters --------------------
latentDim   = 2;
beta        = 5e-4;
batchSize   = 32;
numEpochs   = 500;
learnRate   = 3e-4;

% Train/Val split
valFrac = 0.15;
rngSeed = 7;

% Validation
validateEveryEp = max(1, round(numEpochs/15));

% Optional sanity snapshot (forced into TRAIN set)
tPlot = 1;

% Save best model
saveBestModel = true;
[~, baseName, ~] = fileparts(inFile);

betaStr = strrep(sprintf('%.0e', beta), '-', 'm');
lrStr   = strrep(sprintf('%.0e', learnRate), '-', 'm');

bestModelFile = sprintf( ...
    "bestModel_betaVAE_%s_%dx%d_Nt%d_lat%d_beta%s_bs%d_ep%d_lr%s.mat", ...
    baseName, Nx, Ny, Nt, latentDim, betaStr, batchSize, numEpochs, lrStr);

%% -------------------- Prepare data --------------------
% Convert Tensor [2,Nx,Ny,Nt] -> Data [Nx,Ny,2,Nt]
Data = permute(Tensor, [2 3 1 4]);  % Nx x Ny x 2 x Nt

% --- Fluctuating component (needed for Ek/error metrics) ---
uMean = mean(Data(:,:,1,:), 4);
vMean = mean(Data(:,:,2,:), 4);

DataFluc = Data;
DataFluc(:,:,1,:) = Data(:,:,1,:) - uMean;
DataFluc(:,:,2,:) = Data(:,:,2,:) - vMean;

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

fprintf('Prepared Data size     : %s\n', mat2str(size(Data)));
fprintf('Prepared DataN size    : %s\n', mat2str(size(DataN)));
fprintf('Prepared DataFluc size : %s\n', mat2str(size(DataFluc)));
fprintf('muC = [%g, %g]\n', double(muC(1,1,1)), double(muC(1,1,2)));
fprintf('stdC = [%g, %g]\n', double(stdC(1,1,1)), double(stdC(1,1,2)));

%% -------------------- Train/Val split --------------------
rng(rngSeed);
idxAll = randperm(Nt);

nVal   = max(1, round(valFrac * Nt));
valIdx = idxAll(1:nVal);
trIdx  = idxAll(nVal+1:end);

% Force sanity snapshot into TRAIN set
tPlot = max(1, min(tPlot, Nt));
if ismember(tPlot, valIdx)
    valIdx(valIdx == tPlot) = trIdx(1);
    trIdx(1) = tPlot;
end

DataN_tr    = DataN(:,:,:,trIdx);
DataN_va    = DataN(:,:,:,valIdx);
DataFluc_va = DataFluc(:,:,:,valIdx);

fprintf("\n========== TRAIN/VAL SPLIT (CYLINDER) ==========\n");
fprintf("Seed: %d | Number of snapshots = %d\n", rngSeed, Nt);
fprintf("Train: %d | Val: %d\n", numel(trIdx), numel(valIdx));
fprintf("Validation frequency: every %d epochs\n", validateEveryEp);
fprintf("================================================\n\n");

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
valErrUVHist   = NaN(numEpochs,1);

valEkUHist     = NaN(numEpochs,1);
valEkUVHist    = NaN(numEpochs,1);
valDetRHist    = NaN(numEpochs,1);

%% -------------------- Build Encoder/Decoder --------------------
[encoderLG, decoderLG] = buildBetaVAE_Flow(Nx, Ny, C, latentDim);

enc = dlnetwork(encoderLG);
dec = dlnetwork(decoderLG);

% Adam state
avgGradEnc = []; avgSqGradEnc = [];
avgGradDec = []; avgSqGradDec = [];

%% -------------------- Training start message --------------------
fprintf("========== TRAINING STARTS (CYLINDER) ==========\n");
fprintf("Nx=%d Ny=%d C=%d | latentDim=%d | beta=%.4g | LR=%.1e\n", ...
    Nx, Ny, C, latentDim, beta, learnRate);
fprintf("batchSize=%d | numEpochs=%d | iters/epoch=%d | total iters=%d\n", ...
    batchSize, numEpochs, itersPerEpoch, totalIters);
fprintf("Best model file: %s\n", bestModelFile);
fprintf("================================================\n\n");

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

        Xbatch = next(mbqTr);   % dlarray [Nx,Ny,2,B]

        [loss, gradEnc, gradDec, reconLoss, klLoss] = dlfeval( ...
            @modelGradientsFlow, enc, dec, Xbatch, beta, Nx, Ny);

        % Accumulate epoch averages
        sumLossTrain  = sumLossTrain  + double(gather(extractdata(loss)));
        sumReconTrain = sumReconTrain + double(gather(extractdata(reconLoss)));
        sumKLTrain    = sumKLTrain    + double(gather(extractdata(klLoss)));

        % Adam update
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

    % Console print (same style as channel-flow code)
    progress = 100 * iteration / totalIters;
    fprintf("Epoch %3d/%d | Iter %6d/%d (%.1f%%) | Loss %.6f | Recon %.6f | KL %.6f | beta %.4g\n", ...
        epoch, numEpochs, iteration, totalIters, progress, ...
        epochLoss, epochRecon, epochKL, beta);

    %% ---------------- Validation ----------------
    if mod(epoch, validateEveryEp) == 0 || epoch == numEpochs

        [valLoss, valRecon, valKL] = computeValidationLoss(enc, dec, mbqVa, beta, Nx, Ny);
        [valErr_u, valErr_uv] = computeErrCylinder(enc, dec, DataN_va, DataFluc_va, muC, stdC, uMean, vMean, Nx, Ny);
        [valEk_u, valEk_uv] = computeEkCylinder(enc, dec, DataN_va, DataFluc_va, muC, stdC, uMean, vMean, Nx, Ny);
        valDetR = computeDetR(enc, DataN_va, latentDim);

        valIterHist(epoch)  = iteration;
        valLossHist(epoch)  = valLoss;
        valReconHist(epoch) = valRecon;
        valKLHist(epoch)    = valKL;

        valErrUHist(epoch)  = valErr_u;
        valErrUVHist(epoch) = valErr_uv;

        valEkUHist(epoch)   = valEk_u;
        valEkUVHist(epoch)  = valEk_uv;
        valDetRHist(epoch)  = valDetR;

        fprintf(">>> VALIDATION epoch %d | ValLoss %.6f | ValRecon %.6f | ValKL %.6f | Err_u %.6f | Err_uv %.6f | Ek_u %.2f%% | Ek_uv %.2f%% | detR %.6e\n", ...
            epoch, valLoss, valRecon, valKL, valErr_u, valErr_uv, valEk_u, valEk_uv, valDetR);

        if saveBestModel && valLoss < bestValLoss
            bestValLoss = valLoss;
            bestEnc = enc;
            bestDec = dec;

            fprintf("*** Saving new best model at epoch %d | Iter %d | ValLoss = %.6f | File: %s\n", ...
                epoch, iteration, valLoss, bestModelFile);

            save(bestModelFile, ...
                "bestEnc","bestDec","muC","stdC","Nx","Ny","latentDim","beta", ...
                "valIdx","trIdx","rngSeed","x","y","inFile", ...
                "trainLossHist","trainReconHist","trainKLHist", ...
                "valIterHist","valLossHist","valReconHist","valKLHist", ...
                "valErrUHist","valErrUVHist","valEkUHist","valEkUVHist","valDetRHist", ...
                "bestValLoss", ...
                "-v7.3");
        end
    end
end

fprintf("========== TRAINING ENDS (CYLINDER) ==========\n");
fprintf("Total iterations: %d\n", iteration);
fprintf("Best val loss: %.6f\n", bestValLoss);
fprintf("================================================\n\n");

%% ================= LEARNING CURVES =================
epochs = 1:numEpochs;
validEpochs = find(~isnan(valIterHist));

figure;
plot(epochs, trainReconHist, 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Train recon MSE (normalized)");
title("Training reconstruction error vs epoch - CYLINDER");
grid on;

figure;
plot(epochs, trainLossHist, 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Train total loss");
title("Training total loss vs epoch - CYLINDER");
grid on;

figure;
plot(epochs, trainKLHist, 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Train KL");
title("Training KL vs epoch - CYLINDER");
grid on;

figure;
plot(validEpochs, valReconHist(validEpochs), 'o-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Val recon MSE (normalized)");
title("Validation reconstruction error vs epoch - CYLINDER");
grid on;

figure;
plot(validEpochs, valErrUHist(validEpochs), 'o-', 'LineWidth', 1.5); hold on;
plot(validEpochs, valErrUVHist(validEpochs), 's-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Validation error (SSE/EN)");
title("Validation error vs epoch - CYLINDER");
legend("Err_u","Err_{uv}","Location","best");
grid on;

figure;
plot(validEpochs, valEkUHist(validEpochs), 'o-', 'LineWidth', 1.5); hold on;
plot(validEpochs, valEkUVHist(validEpochs), 's-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("Validation kinetic energy reconstruction (%)");
title("Validation kinetic energy vs epoch - CYLINDER");
legend("Ek_u","Ek_{uv}","Location","best");
grid on;

figure;
plot(validEpochs, valDetRHist(validEpochs), 'o-', 'LineWidth', 1.5);
xlabel("Epoch"); ylabel("det(R) * 100");
title("Validation determinant vs epoch - CYLINDER");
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
[mu0, ~] = forward(encFinal, X0);
XrecN = forward(decFinal, mu0);
XrecN = centerCropSSCB(XrecN, Nx, Ny);

XrecN_num = squeeze(gather(extractdata(XrecN))); % Nx x Ny x 2
Xtrue     = squeeze(Data(:,:,:,kVal));

uRec = XrecN_num(:,:,1) * stdC(1,1,1) + muC(1,1,1);
vRec = XrecN_num(:,:,2) * stdC(1,1,2) + muC(1,1,2);

figure;
tiledlayout(2,3,"Padding","compact","TileSpacing","compact");

nexttile; imagesc(Xtrue(:,:,1)); axis image; colorbar; title("u true (VAL)");
nexttile; imagesc(uRec);         axis image; colorbar; title("u recon (VAL)");
nexttile; imagesc(uRec - Xtrue(:,:,1)); axis image; colorbar; title("u error (VAL)");

nexttile; imagesc(Xtrue(:,:,2)); axis image; colorbar; title("v true (VAL)");
nexttile; imagesc(vRec);         axis image; colorbar; title("v recon (VAL)");
nexttile; imagesc(vRec - Xtrue(:,:,2)); axis image; colorbar; title("v error (VAL)");

sgtitle(sprintf("Final VAL reconstruction CYLINDER (k=%d)", kVal));

%% ========================== FUNCTIONS ==========================

function [loss, gradEnc, gradDec, reconLoss, klLoss] = modelGradientsFlow(enc, dec, X, beta, Nx, Ny)
% X: dlarray [Nx,Ny,C,B] (SSCB)

[mu, logVar] = forward(enc, X);

% Reparameterization trick
eps   = randn(size(mu), "like", mu);
sigma = exp(0.5 * logVar);
Z     = mu + sigma .* eps;

Xhat = forward(dec, Z);
Xhat = centerCropSSCB(Xhat, Nx, Ny);

diff = Xhat - X;
reconLoss = mean(diff.^2, "all");

klPerSample = 0.5 * sum(exp(logVar) + mu.^2 - 1 - logVar, 1);
klLoss = mean(klPerSample);

loss = reconLoss + beta * klLoss;

gradEnc = dlgradient(loss, enc.Learnables);
gradDec = dlgradient(loss, dec.Learnables);
end

function [valLoss, valRecon, valKL] = computeValidationLoss(enc, dec, mbqVa, beta, Nx, Ny)
reset(mbqVa);
sumL=0; sumR=0; sumK=0; nb=0;

while hasdata(mbqVa)
    nb = nb + 1;
    X = next(mbqVa);
    [L, R, K] = dlfeval(@valForwardLoss, enc, dec, X, beta, Nx, Ny);
    sumL = sumL + double(gather(extractdata(L)));
    sumR = sumR + double(gather(extractdata(R)));
    sumK = sumK + double(gather(extractdata(K)));
end

valLoss  = sumL / max(1,nb);
valRecon = sumR / max(1,nb);
valKL    = sumK / max(1,nb);
end

function [loss, reconLoss, klLoss] = valForwardLoss(enc, dec, X, beta, Nx, Ny)
[mu, logVar] = forward(enc, X);
Z = mu;   % deterministic validation

Xhat = forward(dec, Z);
Xhat = centerCropSSCB(Xhat, Nx, Ny);

diff = Xhat - X;
reconLoss = mean(diff.^2, "all");

klPerSample = 0.5 * sum(exp(logVar) + mu.^2 - 1 - logVar, 1);
klLoss = mean(klPerSample);

loss = reconLoss + beta * klLoss;
end

function [err_u, err_uv] = computeErrCylinder(enc, dec, DataN_set, DataFluc_set, muC, stdC, uMean, vMean, Nx, Ny)
NtSet = size(DataN_set,4);

num_u  = 0; den_u  = 0;
num_uv = 0; den_uv = 0;

for t = 1:NtSet
    Xt = dlarray(single(DataN_set(:,:,:,t)), "SSCB");
    [mu, ~] = forward(enc, Xt);

    XrecN = forward(dec, mu);
    XrecN = centerCropSSCB(XrecN, Nx, Ny);
    XrecN = squeeze(gather(extractdata(XrecN)));

    uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
    vRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

    uRecP = uRec - uMean;
    vRecP = vRec - vMean;

    uTrueP = squeeze(DataFluc_set(:,:,1,t));
    vTrueP = squeeze(DataFluc_set(:,:,2,t));

    du = uTrueP - uRecP;
    dv = vTrueP - vRecP;

    num_u  = num_u  + sum(du(:).^2);
    den_u  = den_u  + sum(uTrueP(:).^2);

    num_uv = num_uv + sum(du(:).^2) + sum(dv(:).^2);
    den_uv = den_uv + sum(uTrueP(:).^2) + sum(vTrueP(:).^2);
end

err_u  = num_u  / max(den_u,  1e-12);
err_uv = num_uv / max(den_uv, 1e-12);
end

function detR = computeDetR(enc, DataN_set, latentDim)
NtSet = size(DataN_set,4);
Z = zeros(latentDim, NtSet, 'single');

for t = 1:NtSet
    Xt = dlarray(single(DataN_set(:,:,:,t)), "SSCB");
    [mu, ~] = forward(enc, Xt);
    zt = gather(extractdata(mu));
    Z(:,t) = zt(:);
end

C = cov(double(Z.'));
D = sqrt(diag(C));
D(D < 1e-12) = 1;

R = C ./ (D*D.');
R(1:latentDim+1:end) = 1;

detR = det(R) * 100;
end

function [Ek_u, Ek_uv] = computeEkCylinder(enc, dec, DataN_set, DataFluc_set, muC, stdC, uMean, vMean, Nx, Ny)
[err_u, err_uv] = computeErrCylinder(enc, dec, DataN_set, DataFluc_set, muC, stdC, uMean, vMean, Nx, Ny);
Ek_u  = (1 - err_u)  * 100;
Ek_uv = (1 - err_uv) * 100;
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

function [encLG, decLG] = buildBetaVAE_Flow(Nx, Ny, C, latentDim)
% Same cylinder architecture as your original script

Hx = ceil(Nx/2); Hy = ceil(Ny/2);
Hx = ceil(Hx/2); Hy = ceil(Hy/2);

%% ---------------- Encoder ----------------
encLG = layerGraph([
    imageInputLayer([Nx Ny C], "Normalization","none", "Name","in")

    convolution2dLayer(3, 32, "Padding","same", "Stride",2, "Name","conv1")
    reluLayer("Name","relu1")

    convolution2dLayer(3, 64, "Padding","same", "Stride",2, "Name","conv2")
    reluLayer("Name","relu2")

    fullyConnectedLayer(256, "Name","fc1")
    reluLayer("Name","relu3")
]);

muHead = fullyConnectedLayer(latentDim, "Name","mu");
lvHead = fullyConnectedLayer(latentDim, "Name","logvar");

encLG = addLayers(encLG, muHead);
encLG = addLayers(encLG, lvHead);
encLG = connectLayers(encLG, "relu3", "mu");
encLG = connectLayers(encLG, "relu3", "logvar");

%% ---------------- Decoder ----------------
reshapeFcn = @(x) dlarray(reshape(x, Hx, Hy, 64, []), "SSCB");

decLayers = [
    featureInputLayer(latentDim, "Name","z")

    fullyConnectedLayer(Hx*Hy*64, "Name","fc1")
    reluLayer("Name","relu1")

    functionLayer(reshapeFcn, "Name","reshape", "Formattable", true)

    transposedConv2dLayer(3, 32, "Stride",2, "Cropping","same", "Name","tconv1")
    reluLayer("Name","relu2")

    transposedConv2dLayer(3, 16, "Stride",2, "Cropping","same", "Name","tconv2")
    reluLayer("Name","relu3")

    convolution2dLayer(3, C, "Padding","same", "Name","out")
];

decLG = layerGraph(decLayers);
end