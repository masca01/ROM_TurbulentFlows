%% ============================================================
% Easy-Attention Transformer for Latent-Space Temporal Prediction
%
% Workflow:
%   1. Select any trained beta-VAE model (cylinder, channel, box, edge)
%   2. Encode ALL snapshots -> latent time series R [Nt x d]
%   3. Train easy-attention transformer to predict r(t+1) given
%      the previous T_delay time steps  (sequential split, testFrac=0.01)
%   4. Non-autoregressive prediction on test set (true-input windows)
%   5. Decode predictions back to physical space via saved VAE decoder
%   6. Validation plots (loss, latent trajectories, phase portrait,
%      L2 error vs horizon, decoded fields)
%
% Architecture auto-scales to dataset size:
%   Nt <  1 500  ->  T_delay=16, dmodel=32, nBlocks=2  (cylinder)
%   Nt >= 1 500  ->  T_delay=64, dmodel=64, nBlocks=4  (channel/box)
%
% Reference:
%   Solera-Rico et al., Nature Communications 2024
%   Easy attention: Sanchis-Agudo et al., arXiv:2308.12874 (K = Q)
%
% NOTE ON IMPLEMENTATION:
%   Params are stored as a FLAT struct (no cell arrays) so that
%   both dlgradient() and adamupdate() work correctly on all
%   MATLAB versions.  Fields are named  bl1_attn_Wq ... bl4_ffn_b2.
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% ============================================================
%  SECTION 1 — Select and load beta-VAE model
%% ============================================================
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
projectRoot = fileparts(fileparts(codeFolder));
bestModDir  = fullfile(projectRoot, 'ROM_TurbulentFlows_bestModels');

[mFile, mPath] = uigetfile( ...
    fullfile(bestModDir, 'bestModel_betaVAE*.mat'), ...
    'Select a trained beta-VAE model (.mat)');
if isequal(mFile,0), error('No model selected.'); end

M = load(fullfile(mPath, mFile));
fprintf('Loaded model: %s\n', mFile);

bestEnc   = M.bestEnc;
bestDec   = M.bestDec;
muC       = M.muC;
stdC      = M.stdC;
latentDim = M.latentDim;

if isfield(M,'Nx'), NxCrop = M.Nx; else, NxCrop = []; end
if isfield(M,'Ny'), NyCrop = M.Ny; else, NyCrop = []; end

fprintf('latentDim = %d\n', latentDim);

%% ============================================================
%  SECTION 2 — Load raw data and encode -> latent series R
%% ============================================================
dataAutoFound = false;
if isfield(M,'inFile') && exist(M.inFile,'file')
    inFile        = M.inFile;
    dataAutoFound = true;
    fprintf('Auto-located data: %s\n', inFile);
end
if ~dataAutoFound
    dataDir = fullfile(projectRoot,'ROM_TurbulentFlows_DATA');
    [dFile,dPath] = uigetfile(fullfile(dataDir,'**','*.mat'), ...
        'Select the corresponding raw data file');
    if isequal(dFile,0), error('No data file selected.'); end
    inFile = fullfile(dPath, dFile);
end

D = load(inFile);
fprintf('Loaded data: %s\n', inFile);

C = size(muC,3);

if isfield(D,'Tensor')
    Tensor  = D.Tensor;
    [~,Nrows,Ncols,Nt] = size(Tensor);
    DataRaw = single(permute(Tensor,[2 3 1 4]));
    if isempty(NxCrop), NxCrop = Nrows; NyCrop = Ncols; end
    fprintf('Cylinder: [%d x %d x C=%d x Nt=%d]\n',Nrows,Ncols,C,Nt);
elseif isfield(D,'UW') || isfield(D,'U')
    if isfield(D,'UW'), V = D.UW; else, V = D.U; end
    [Nt,Nz,NxD,~] = size(V);
    Nrows = Nz; Ncols = NxD;
    DataRaw = single(permute(V(:,:,:,1:C),[2 3 4 1]));
    if isempty(NxCrop), NxCrop = Nrows; NyCrop = Ncols; end
    fprintf('Channel/Box: [%d x %d x C=%d x Nt=%d]\n',Nrows,Ncols,C,Nt);
else
    error('Unknown data format. Expected Tensor, UW, or U field.');
end

DataN = DataRaw;
for c = 1:C
    DataN(:,:,c,:) = (DataRaw(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
end

fprintf('Encoding %d snapshots (d=%d)...\n', Nt, latentDim);
encBatch = 64;
R = zeros(Nt, latentDim, 'single');
for t = 1:encBatch:Nt
    t2 = min(t+encBatch-1, Nt);
    Xb = dlarray(DataN(:,:,:,t:t2),'SSCB');
    [mu_enc,~] = forward(bestEnc, Xb);
    mv = reshape(gather(extractdata(mu_enc)), latentDim, []);
    R(t:t2,:) = mv';
end
fprintf('Latent series R: [%d x %d]\n', size(R,1), size(R,2));

%% ============================================================
%  SECTION 3 — Hyperparameters  (auto-scaled to dataset size)
%% ============================================================
testFrac = 0.01;   % fraction of snapshots held out for testing (last steps)
nTest0   = max(5, round(testFrac * Nt));
nTrain0  = Nt - nTest0;        % preview split (used only for normalization + hyperparams)

% Normalize latent codes (training-set statistics only, computed before hyperparams)
R_mean = mean(R(1:nTrain0, :), 1);           % [1, d]
R_std  = std( R(1:nTrain0, :), 0, 1) + 1e-8; % [1, d]
R      = (R - R_mean) ./ R_std;               % normalized in-place
fprintf('Latent codes normalized per dim (train-set mean/std).\n\n');

if nTrain0 < 1500
    % Small dataset (cylinder: Nt=500) — compact model
    T_delay   = 16;
    dmodel    = 32;
    nHeads    = 4;
    nBlocks   = 2;
    ffnDim    = 64;
    batchSize = 32;     % few windows → small batch for more grad steps
    numEpochs = 2000;
    fprintf('Small dataset detected -> compact model\n');
else
    % Large dataset (channel/box: Nt>=4000) — full paper model
    T_delay   = 64;
    dmodel    = 64;
    nHeads    = 4;
    nBlocks   = 4;
    ffnDim    = 128;
    batchSize = 128;
    numEpochs = 1000;
    fprintf('Large dataset detected -> full paper model\n');
end

d = latentDim;

learnRate_0   = 1e-3;
learnRate_end = 3e-4;   % paper: 1e-3 -> 3e-4 over training
patience      = 50;     % early stopping: max epochs without val improvement
valEvery      = max(1, round(numEpochs/20));

[~,mBase]  = fileparts(mFile);
saveFile   = sprintf('bestTransformer_%s_T%d_dm%d_nh%d_nb%d.mat', ...
    mBase, T_delay, dmodel, nHeads, nBlocks);

fprintf('\n=== TRANSFORMER HYPERPARAMETERS ===\n');
fprintf('d=%d | T_delay=%d | dmodel=%d | nHeads=%d | nBlocks=%d | ffnDim=%d\n', ...
    d, T_delay, dmodel, nHeads, nBlocks, ffnDim);
fprintf('Epochs=%d | batchSize=%d | lr0=%.1e -> lrEnd=%.1e\n', ...
    numEpochs, batchSize, learnRate_0, learnRate_end);
fprintf('Save file: %s\n', saveFile);
fprintf('=====================================\n\n');

%% ============================================================
%  SECTION 4 — Sequential 90/10 split + sliding windows
%% ============================================================
nTest  = max(5, round(testFrac * Nt));
nTrain = Nt - nTest;

R_train = R(1:nTrain, :);
R_test  = R(nTrain+1:end, :);

nWins = nTrain - T_delay;
if nWins < 1
    error('Not enough training data for T_delay=%d. Reduce T_delay.', T_delay);
end

X_wins = zeros(T_delay, d, nWins, 'single');
Y_wins = zeros(d, nWins, 'single');
for w = 1:nWins
    X_wins(:,:,w) = R_train(w : w+T_delay-1, :);
    Y_wins(:,w)   = R_train(w+T_delay, :)';
end

fprintf('Train: %d steps | Test: %d steps | Windows: %d\n', ...
    nTrain, nTest, nWins);

%% ============================================================
%  SECTION 5 — Positional encoding + parameter init
%% ============================================================
PE = positionalEncoding(T_delay, dmodel);   % [dmodel, T_delay]  constant

rng(42);
params = initParams(d, dmodel, nHeads, nBlocks, ffnDim, T_delay);
fprintf('Parameters: ~%d\n', countParams(params));

%% ============================================================
%  SECTION 6 — Build fixed validation set
%% ============================================================
R_valSeq = [R_train(end-T_delay+1:end, :); R_test];
nValWins = size(R_valSeq,1) - T_delay;
X_val    = zeros(T_delay, d, nValWins, 'single');
Y_val    = zeros(d, nValWins, 'single');
for w = 1:nValWins
    X_val(:,:,w) = R_valSeq(w : w+T_delay-1, :);
    Y_val(:,w)   = R_valSeq(w+T_delay, :)';
end
Xval_dl = dlarray(X_val);
Yval_dl = dlarray(Y_val);

%% ============================================================
%  SECTION 7 — Training loop
%% ============================================================
avgGrad     = [];
avgSqGrad   = [];
iter        = 0;
bestValLoss = inf;
bestParams  = params;
noImprovCnt = 0;
decayRate   = (learnRate_end / learnRate_0)^(1/numEpochs);
clipVal     = 1.0;   % gradient norm clipping threshold

trainLossHist = NaN(numEpochs,1);
valLossHist   = NaN(numEpochs,1);

fprintf('========== TRAINING STARTS ==========\n');

for epoch = 1:numEpochs
    lr   = learnRate_0 * decayRate^(epoch-1);
    perm = randperm(nWins);
    Xs   = X_wins(:,:,perm);
    Ys   = Y_wins(:,perm);

    sumLoss  = 0;
    nBatches = 0;

    for b = 1:batchSize:nWins
        b2 = min(b+batchSize-1, nWins);
        Xb = dlarray(Xs(:,:,b:b2));
        Yb = dlarray(Ys(:,b:b2));

        [loss, grads] = dlfeval(@lossAndGrad, params, Xb, Yb, ...
            PE, d, T_delay, dmodel, nHeads, nBlocks, ffnDim);

        % Gradient norm clipping
        fn = fieldnames(grads);
        gn = 0;
        for fi = 1:numel(fn)
            g  = extractdata(grads.(fn{fi}));
            gn = gn + sum(g(:).^2);
        end
        gn = sqrt(double(gn));
        if gn > clipVal
            scale = clipVal / gn;
            for fi = 1:numel(fn)
                grads.(fn{fi}) = grads.(fn{fi}) * scale;
            end
        end

        [params, avgGrad, avgSqGrad] = adamupdate(params, grads, ...
            avgGrad, avgSqGrad, iter+1, lr);
        iter     = iter + 1;
        sumLoss  = sumLoss + double(gather(extractdata(loss)));
        nBatches = nBatches + 1;
    end

    trainLossHist(epoch) = sumLoss / nBatches;

    if mod(epoch, valEvery)==0 || epoch==numEpochs
        valL    = dlfeval(@lossOnly, params, Xval_dl, Yval_dl, ...
            PE, d, T_delay, dmodel, nHeads, nBlocks, ffnDim);
        valLoss = double(gather(extractdata(valL)));
        valLossHist(epoch) = valLoss;

        fprintf('Epoch %4d/%d | Train %.5f | Val %.5f | lr %.2e\n', ...
            epoch, numEpochs, trainLossHist(epoch), valLoss, lr);

        if valLoss < bestValLoss
            bestValLoss = valLoss;
            bestParams  = params;
            noImprovCnt = 0;
            fprintf('  *** Best at epoch %d  ValLoss=%.5f\n', epoch, valLoss);
            save(saveFile,'bestParams','PE','d','dmodel','nHeads','nBlocks', ...
                'ffnDim','T_delay','mFile','trainLossHist','valLossHist', ...
                'bestValLoss','nTrain','nTest','R_mean','R_std','-v7.3');
        else
            noImprovCnt = noImprovCnt + 1;
            if noImprovCnt >= patience
                fprintf('  Early stopping at epoch %d (no improvement for %d val checks).\n', ...
                    epoch, patience);
                break;
            end
        end
    else
        fprintf('Epoch %4d/%d | Train %.5f | lr %.2e\n', ...
            epoch, numEpochs, trainLossHist(epoch), lr);
    end
end

fprintf('========== TRAINING ENDS  ==========\n');
fprintf('Best val loss: %.5f\n\n', bestValLoss);

%% ============================================================
%  SECTION 8 — Recursive prediction on test set
%% ============================================================
fprintf('Non-autoregressive prediction on %d test steps (true-input windows)...\n', nTest);
R_pred = zeros(nTest, d, 'single');

for t = 1:nTest
    tGlobal = nTrain + t;
    win  = R(tGlobal-T_delay : tGlobal-1, :);   % T_delay TRUE steps, no feedback
    Xw   = dlarray(reshape(single(win), T_delay, d, 1));
    rhat = gather(extractdata( ...
        predictStep(bestParams, Xw, PE, d, T_delay, dmodel, nHeads, nBlocks, ffnDim)));
    R_pred(t,:) = reshape(rhat, 1, d);
end
fprintf('Prediction done.\n\n');

%% ============================================================
%  SECTION 9 — Plots
%% ============================================================
epAx      = (1:numEpochs)';
valEpochs = find(~isnan(valLossHist));
tTest     = (1:nTest)';

% --- Plot 1: Loss curves ---
figure('Name','Loss curves');
semilogy(epAx, trainLossHist, 'b', 'LineWidth',1.5); hold on;
semilogy(valEpochs, valLossHist(valEpochs), 'ro-', 'LineWidth',1.5);
xlabel('Epoch'); ylabel('MSE (log scale)');
title(sprintf('Transformer training loss — %s', mBase));
legend('Train','Validation','Location','best'); grid on;

% --- Plot 2: Latent trajectories ---
nPM = min(d,6);
figure('Name','Latent trajectories');
for i = 1:nPM
    subplot(nPM,1,i);
    plot(tTest, R_test(:,i),  'b',  'LineWidth',1.2); hold on;
    plot(tTest, R_pred(:,i),  'r--','LineWidth',1.2);
    ylabel(sprintf('r_{%d}(t)',i)); grid on;
    if i==1
        title('Latent trajectories on test set: true (blue) vs predicted (red)');
        legend('True','Predicted','Location','best');
    end
end
xlabel('Test time step');

% --- Plot 3: Phase portrait r1 vs r2 ---
if d >= 2
    figure('Name','Phase portrait');
    plot(R_test(:,1), R_test(:,2), 'b.','MarkerSize',4); hold on;
    plot(R_pred(:,1), R_pred(:,2), 'r.','MarkerSize',4);
    xlabel('r_1'); ylabel('r_2');
    title(sprintf('Phase portrait r_1–r_2 (test set) — %s', mBase));
    legend('True','Predicted','Location','best');
    grid on; axis equal;
end

% --- Plot 4: Per-step L2 prediction error ---
stepErr = sqrt(sum((R_pred - R_test).^2, 2));   % [nTest, 1]
figure('Name','Per-step L2 error');
stem(tTest, stepErr, 'filled', 'LineWidth', 1.5);
xlabel('Test time step'); ylabel('L2 error');
title(sprintf('Per-step prediction error (non-autoregressive) — %s', mBase));
grid on;

% --- Plot 5: Decoded flow fields ---
nDP = min(3, nTest);
try
    figure('Name','Decoded fields');
    tl = tiledlayout(nDP, 3,'Padding','compact','TileSpacing','compact');
    title(tl, sprintf('Decoded fields — %s', mBase));
    for k = 1:nDP
        % Denormalize latent codes before passing to decoder
        rt_phys = single((R_test(k,:) .* R_std + R_mean)');
        rp_phys = single((R_pred(k,:) .* R_std + R_mean)');
        rt = dlarray(rt_phys);
        rp = dlarray(rp_phys);
        Xt = gather(extractdata(forward(bestDec, rt)));
        Xp = gather(extractdata(forward(bestDec, rp)));
        Xt = cropField(Xt, NxCrop, NyCrop);
        Xp = cropField(Xp, NxCrop, NyCrop);
        uOrig = squeeze(DataRaw(:,:,1, nTrain+k));
        uTrue = squeeze(Xt(:,:,1))*stdC(1,1,1) + muC(1,1,1);
        uPred = squeeze(Xp(:,:,1))*stdC(1,1,1) + muC(1,1,1);
        nexttile; imagesc(uOrig);  axis image; colorbar; title(sprintf('u orig (t+%d)',k));
        nexttile; imagesc(uTrue);  axis image; colorbar; title(sprintf('u dec-true (t+%d)',k));
        nexttile; imagesc(uPred);  axis image; colorbar; title(sprintf('u dec-pred (t+%d)',k));
    end
catch ME
    warning('Decoded field plot failed: %s', ME.message);
end

fprintf('All plots generated.\n');

%% ============================================================
%  LOCAL FUNCTIONS
%% ============================================================

% ---- dlfeval wrappers ----
function [loss, grads] = lossAndGrad(params, Xb, Yb, PE, d, T, dmodel, nH, nB, ffnD)
    Yhat  = tFwd(params, Xb, PE, d, T, dmodel, nH, nB, ffnD);
    loss  = mean((Yhat - Yb).^2, 'all');
    grads = dlgradient(loss, params);
end

function loss = lossOnly(params, Xb, Yb, PE, d, T, dmodel, nH, nB, ffnD)
    Yhat = tFwd(params, Xb, PE, d, T, dmodel, nH, nB, ffnD);
    loss = mean((Yhat - Yb).^2, 'all');
end

function Yhat = predictStep(params, Xw, PE, d, T, dmodel, nH, nB, ffnD)
    Yhat = tFwd(params, Xw, PE, d, T, dmodel, nH, nB, ffnD);
end

% ---- Transformer forward pass ----
% X:    [T, d, B]
% Yhat: [d, B]
function Yhat = tFwd(params, X, PE, d, T, dmodel, nHeads, nBlocks, ffnDim)
    [~,~,B] = size(X);

    % 1) Input embedding  d -> dmodel
    Xf = reshape(X, T*B, d)';                     % [d, T*B]
    H  = params.embed_W * Xf + params.embed_b;    % [dmodel, T*B]
    H  = reshape(H, dmodel, T, B);                % [dmodel, T, B]

    % 2) Positional encoding (constant, broadcast over B)
    H = H + reshape(PE, dmodel, T, 1);

    % 3) Transformer encoder blocks
    for k = 1:nBlocks
        ks = num2str(k);

        % Multi-head self-attention using pagemtimes (no cell arrays, AD-safe)
        Wq = params.(['bl' ks '_attn_Wq']);
        Wk = params.(['bl' ks '_attn_Wk']);
        Wv = params.(['bl' ks '_attn_Wv']);
        Wo = params.(['bl' ks '_attn_Wo']);
        H_attn = mhSelfAttn(Wq, Wk, Wv, Wo, H, nHeads, dmodel, T, B);

        % Residual + LayerNorm 1
        ln1g = params.(['bl' ks '_ln1_g']);
        ln1b = params.(['bl' ks '_ln1_b']);
        H = lnFn(H + H_attn, ln1g, ln1b);

        % Feed-forward  dmodel -> ffnDim -> dmodel  (ReLU)
        W1 = params.(['bl' ks '_ffn_W1']);
        b1 = params.(['bl' ks '_ffn_b1']);
        W2 = params.(['bl' ks '_ffn_W2']);
        b2 = params.(['bl' ks '_ffn_b2']);
        Hf = reshape(H, dmodel, T*B);
        Hf = max(W1*Hf + b1, 0);          % [ffnDim, T*B]
        Hf = W2*Hf + b2;                  % [dmodel, T*B]
        Hf = reshape(Hf, dmodel, T, B);

        % Residual + LayerNorm 2
        ln2g = params.(['bl' ks '_ln2_g']);
        ln2b = params.(['bl' ks '_ln2_b']);
        H = lnFn(H + Hf, ln2g, ln2b);
    end

    % 4) Last time step -> output FC
    H_last = reshape(H(:,T,:), dmodel, B);        % [dmodel, B]
    Yhat   = params.out_W * H_last + params.out_b; % [d, B]
end

% ---- Multi-Head Self-Attention via pagemtimes (no cell arrays, AD-safe) ----
% Heads interleaved into batch dimension: no per-head loop, no dynamic field names.
% H:     [dmodel, T, B]
% H_out: [dmodel, T, B]
function H_out = mhSelfAttn(Wq, Wk, Wv, Wo, H, nHeads, dmodel, T, B)
    d_h = dmodel / nHeads;

    Hf = reshape(H, dmodel, T*B);                    % [dmodel, T*B]
    Q  = reshape(Wq * Hf, dmodel, T, B);
    K  = reshape(Wk * Hf, dmodel, T, B);
    V  = reshape(Wv * Hf, dmodel, T, B);

    % Fold nHeads into the batch dimension -> [d_h, T, nHeads*B]
    Q3 = reshape(permute(reshape(Q, d_h, nHeads, T, B), [1 3 2 4]), d_h, T, nHeads*B);
    K3 = reshape(permute(reshape(K, d_h, nHeads, T, B), [1 3 2 4]), d_h, T, nHeads*B);
    V3 = reshape(permute(reshape(V, d_h, nHeads, T, B), [1 3 2 4]), d_h, T, nHeads*B);

    % Scaled dot-product attention: scores [T, T, nHeads*B]
    scores = pagemtimes(permute(Q3, [2 1 3]), K3) / sqrt(d_h);
    scMax  = max(scores, [], 2);
    ex     = exp(scores - scMax);
    attn   = ex ./ (sum(ex, 2) + 1e-9);             % [T, T, nHeads*B]

    % Weighted context: [d_h, T, nHeads*B]
    ctx = pagemtimes(V3, permute(attn, [2 1 3]));

    % Unfold heads back to feature dim: [dmodel, T, B]
    ctx_back = reshape(permute(reshape(ctx, d_h, T, nHeads, B), [1 3 2 4]), dmodel, T, B);
    H_out = reshape(Wo * reshape(ctx_back, dmodel, T*B), dmodel, T, B);
end

% ---- Layer Normalization (over feature dim 1) ----
function y = lnFn(x, g, b)
    mu  = mean(x, 1);
    sig = sqrt(mean((x-mu).^2, 1) + 1e-5);
    y   = g .* ((x-mu)./sig) + b;
end

% ---- FLAT parameter struct (no cell arrays -> safe with adamupdate) ----
function p = initParams(d, dmodel, nHeads, nBlocks, ffnDim, ~)
    W = @(r,c) dlarray(randn(r,c,'single') * sqrt(2/(r+c)));
    z = @(n)   dlarray(zeros(n,1,'single'));
    o = @(n)   dlarray(ones( n,1,'single'));

    p.embed_W = W(dmodel, d);
    p.embed_b = z(dmodel);

    for k = 1:nBlocks
        ks = num2str(k);
        p.(['bl' ks '_attn_Wq']) = W(dmodel, dmodel);
        p.(['bl' ks '_attn_Wk']) = W(dmodel, dmodel);
        p.(['bl' ks '_attn_Wv']) = W(dmodel, dmodel);
        p.(['bl' ks '_attn_Wo']) = W(dmodel, dmodel);
        p.(['bl' ks '_ln1_g'])   = o(dmodel);
        p.(['bl' ks '_ln1_b'])   = z(dmodel);
        p.(['bl' ks '_ln2_g'])   = o(dmodel);
        p.(['bl' ks '_ln2_b'])   = z(dmodel);
        p.(['bl' ks '_ffn_W1'])  = W(ffnDim, dmodel);
        p.(['bl' ks '_ffn_b1'])  = z(ffnDim);
        p.(['bl' ks '_ffn_W2'])  = W(dmodel, ffnDim);
        p.(['bl' ks '_ffn_b2'])  = z(dmodel);
    end

    p.out_W = W(d, dmodel);
    p.out_b = z(d);
end

% ---- Sinusoidal positional encoding -> [dmodel, T] ----
function pe = positionalEncoding(T, dmodel)
    pos = (0:T-1)';
    dim = 0:2:dmodel-2;
    div = 1 ./ (10000 .^ (dim / dmodel));
    pe  = zeros(dmodel, T);
    ang = pos * div;
    pe(1:2:end,:) = sin(ang)';
    pe(2:2:end,:) = cos(ang)';
end

% ---- Count total learnable parameters ----
function n = countParams(s)
    n = 0;
    fn = fieldnames(s);
    for i = 1:numel(fn)
        v = s.(fn{i});
        if isa(v,'dlarray'), n = n + numel(v);
        elseif isstruct(v),  n = n + countParams(v);
        end
    end
end

% ---- Center-crop decoded field to [Nx, Ny, :, :] ----
function Xc = cropField(X, Nx, Ny)
    H = size(X,1); W = size(X,2);
    if H==Nx && W==Ny, Xc = X; return; end
    r0 = max(1, floor((H-Nx)/2)+1);
    c0 = max(1, floor((W-Ny)/2)+1);
    Xc = X(r0:min(H,r0+Nx-1), c0:min(W,c0+Ny-1), :,:);
end
