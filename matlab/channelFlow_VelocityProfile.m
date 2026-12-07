%% ============================================================
% Compute mean streamwise velocity profile U(y), U+ and y+
% for:
%   1) Raw channel flow data
%   2) POD reconstruction
%   3) beta-VAE reconstruction
%
% Raw data file is selected with uigetfile.
% POD and beta-VAE files are written manually in the script.
%
% Assumes raw MAT file contains either:
%   UV : [Nt, Ny, Nx, 2]  -> (u,v)
% or
%   U  : [Nt, Ny, Nx, 3]  -> (u,v,w)
%
% Also requires:
%   x_points [1 x Nx]
%   y_points [1 x Ny]
%
% This version:
%   - plots U versus y
%   - plots U+ versus y+
%   - defines wall coordinate so that:
%         wall       -> y = 0
%         centerline -> y = 1
%   - computes y+ using distance from the wall
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% ----------- User parameters -----------
u_tau = 0.0499;      % friction velocity
nu    = 5e-5;        % kinematic viscosity

% If true, average over all x positions
averageOverX = false;

% If false, choose one x-location index
xIdx = 10;

% POD rank to use
rPOD = 20;

%% ----------- Locate Data Folder (2 levels up) -----------
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

%% ----------- FILE NAMES (EDIT THESE) -----------
podFile = fullfile(root2Up, 'ROM_TurbulentFlows_bestModels', 'resultsPOD_channelEdge.mat');
vaeFile = fullfile(root2Up, 'ROM_TurbulentFlows_bestModels', 'bestModel_betaVAE_channelEdge_256x256_Nt4000_UVW_Nt20_lat53_betaem04_bs32_ep300_lr3em04.mat');

%% ----------- Load CHANNEL plane data -----------
channelFolder = fullfile(dataFolder, 'CHANNEL_Turbulence');

[fileName, filePath] = uigetfile(fullfile(channelFolder,'*.mat'), ...
    'Select CHANNEL turbulence MAT file (UV or U)');
if isequal(fileName,0)
    error('No file selected.');
end
inFile = fullfile(filePath, fileName);

S = load(inFile);
fprintf('Loaded: %s\n', inFile);

hasUV = isfield(S,'UV');
hasU  = isfield(S,'U');

if ~isfield(S,'x_points') || ~isfield(S,'y_points')
    error('File must contain x_points and y_points.');
end
x = S.x_points(:)';
y_raw = S.y_points(:)';

if isfield(S,'times')
    times = S.times(:)';
else
    if hasUV
        times = 1:size(S.UV,1);
    else
        times = 1:size(S.U,1);
    end
    times = times(:)';
end

if hasUV
    V = S.UV;                 % [Nt, Ny, Nx, 2] => (u,v)
else
    V = S.U;                  % [Nt, Ny, Nx, 3] => (u,v,w)
end

[Nt, Ny, Nx, ~] = size(V);

fprintf('CHANNEL data: Nt=%d, Ny=%d, Nx=%d\n', Nt, Ny, Nx);

%% ----------- Extract raw streamwise velocity u and v -----------
% uRaw, vRaw : [Nt, Ny, Nx]
uRaw = double(V(:,:,:,1));
vRaw = double(V(:,:,:,2));

%% ----------- Compute RAW mean profile U(y) -----------
uMean_t_raw = squeeze(mean(uRaw, 1));   % [Ny, Nx]

if averageOverX
    U_y = mean(uMean_t_raw, 2);         % [Ny,1]
    fprintf('Computed RAW U(y) by averaging over all x positions and all timesteps.\n');
else
    xIdx = max(1, min(Nx, round(xIdx)));
    U_y = uMean_t_raw(:, xIdx);
    fprintf('Computed RAW U(y) at x-index %d (x = %.6f).\n', xIdx, x(xIdx));
end

U_y = U_y(:);

%% ----------- RAW Reynolds shear stress: avg(-u'v') -----------
vMean_t_raw  = squeeze(mean(vRaw, 1));        % [Ny, Nx]
uvMean_t_raw = squeeze(mean(uRaw .* vRaw, 1));% [Ny, Nx]

tau_uv_raw_x = -(uvMean_t_raw - uMean_t_raw .* vMean_t_raw);   % [Ny, Nx]

if averageOverX
    tau_uv_raw_y = mean(tau_uv_raw_x, 2);    % [Ny,1]
else
    tau_uv_raw_y = tau_uv_raw_x(:, xIdx);
end

tau_uv_raw_y = tau_uv_raw_y(:);

fprintf('Computed RAW avg(-u''v'')\n');

%% ----------- RAW RMS fluctuation profiles -----------
uPrimeRaw = uRaw - mean(uRaw, 1);   % [Nt,Ny,Nx]
vPrimeRaw = vRaw - mean(vRaw, 1);   % [Nt,Ny,Nx]

uRMS_t_raw = squeeze(sqrt(mean(uPrimeRaw.^2, 1)));   % [Ny,Nx]
vRMS_t_raw = squeeze(sqrt(mean(vPrimeRaw.^2, 1)));   % [Ny,Nx]

if averageOverX
    uRMS_raw_y = mean(uRMS_t_raw, 2);
    vRMS_raw_y = mean(vRMS_t_raw, 2);
else
    uRMS_raw_y = uRMS_t_raw(:, xIdx);
    vRMS_raw_y = vRMS_t_raw(:, xIdx);
end

uRMS_raw_y = uRMS_raw_y(:);
vRMS_raw_y = vRMS_raw_y(:);

fprintf('Computed RAW RMS profiles\n');

%% ----------- POD reconstruction -----------
Sp = load(podFile);
POD = Sp.resultsPOD_channelEdge;

Phi   = POD.Phi;
Smat  = POD.S;
Vpod  = POD.V;
Umean = POD.Umean;

rPOD = min(rPOD, size(Phi,2));

uMean_t_pod  = zeros(Ny, Nx);
vMean_t_pod  = zeros(Ny, Nx);
uvMean_t_pod = zeros(Ny, Nx);

u2Mean_t_pod = zeros(Ny, Nx);
v2Mean_t_pod = zeros(Ny, Nx);

for t = 1:Nt
    uf_hat = Phi(:,1:rPOD) * (Smat(1:rPOD,1:rPOD) * Vpod(t,1:rPOD)');
    u_full = uf_hat + Umean;

    % assumes state vector is [u(:); v(:)] with shape [Ny,Nx]
    uRec = reshape(u_full(1:Ny*Nx), Ny, Nx);
    vRec = reshape(u_full(Ny*Nx+1:end), Ny, Nx);

    uMean_t_pod  = uMean_t_pod  + uRec;
    vMean_t_pod  = vMean_t_pod  + vRec;
    uvMean_t_pod = uvMean_t_pod + (uRec .* vRec);

    u2Mean_t_pod = u2Mean_t_pod + uRec.^2;
    v2Mean_t_pod = v2Mean_t_pod + vRec.^2;
end

uMean_t_pod  = uMean_t_pod  / Nt;
vMean_t_pod  = vMean_t_pod  / Nt;
uvMean_t_pod = uvMean_t_pod / Nt;

u2Mean_t_pod = u2Mean_t_pod / Nt;
v2Mean_t_pod = v2Mean_t_pod / Nt;

uRMS_t_pod = sqrt(max(u2Mean_t_pod - uMean_t_pod.^2, 0));
vRMS_t_pod = sqrt(max(v2Mean_t_pod - vMean_t_pod.^2, 0));

tau_uv_pod_x = -(uvMean_t_pod - uMean_t_pod .* vMean_t_pod);

if averageOverX
    U_pod_y      = mean(uMean_t_pod, 2);
    tau_uv_pod_y = mean(tau_uv_pod_x, 2);
    uRMS_pod_y   = mean(uRMS_t_pod, 2);
    vRMS_pod_y   = mean(vRMS_t_pod, 2);
else
    U_pod_y      = uMean_t_pod(:, xIdx);
    tau_uv_pod_y = tau_uv_pod_x(:, xIdx);
    uRMS_pod_y   = uRMS_t_pod(:, xIdx);
    vRMS_pod_y   = vRMS_t_pod(:, xIdx);
end

U_pod_y      = U_pod_y(:);
tau_uv_pod_y = tau_uv_pod_y(:);
uRMS_pod_y   = uRMS_pod_y(:);
vRMS_pod_y   = vRMS_pod_y(:);

fprintf('Computed POD U(y) and avg(-u''v'') with rank r = %d\n', rPOD);

%% ----------- beta-VAE reconstruction -----------
Sv = load(vaeFile);

enc = Sv.bestEnc;
dec = Sv.bestDec;
muC = Sv.muC;
stdC = Sv.stdC;

% Build raw tensor [Ny,Nx,2,Nt]
DataRaw = zeros(Ny, Nx, 2, Nt);
DataRaw(:,:,1,:) = permute(uRaw, [2 3 4 1]);
DataRaw(:,:,2,:) = permute(vRaw, [2 3 4 1]);

% Normalize with VAE normalization
DataN = DataRaw;
for c = 1:2
    DataN(:,:,c,:) = (DataRaw(:,:,c,:) - muC(1,1,c)) ./ stdC(1,1,c);
end

uMean_t_vae  = zeros(Ny, Nx);
vMean_t_vae  = zeros(Ny, Nx);
uvMean_t_vae = zeros(Ny, Nx);

u2Mean_t_vae = zeros(Ny, Nx);
v2Mean_t_vae = zeros(Ny, Nx);

for t = 1:Nt
    Xt = dlarray(single(DataN(:,:,:,t)), "SSCB");

    [mu, ~] = forward(enc, Xt);
    XrecN = forward(dec, mu);
    XrecN = centerCropSSCB(XrecN, Ny, Nx);
    XrecN = squeeze(gather(extractdata(XrecN)));   % [Ny,Nx,2]

    uRec = XrecN(:,:,1) * stdC(1,1,1) + muC(1,1,1);
    vRec = XrecN(:,:,2) * stdC(1,1,2) + muC(1,1,2);

    uMean_t_vae  = uMean_t_vae  + uRec;
    vMean_t_vae  = vMean_t_vae  + vRec;
    uvMean_t_vae = uvMean_t_vae + (uRec .* vRec);

    u2Mean_t_vae = u2Mean_t_vae + uRec.^2;
    v2Mean_t_vae = v2Mean_t_vae + vRec.^2;
end

uMean_t_vae  = uMean_t_vae  / Nt;
vMean_t_vae  = vMean_t_vae  / Nt;
uvMean_t_vae = uvMean_t_vae / Nt;

u2Mean_t_vae = u2Mean_t_vae / Nt;
v2Mean_t_vae = v2Mean_t_vae / Nt;

uRMS_t_vae = sqrt(max(u2Mean_t_vae - uMean_t_vae.^2, 0));
vRMS_t_vae = sqrt(max(v2Mean_t_vae - vMean_t_vae.^2, 0));

tau_uv_vae_x = -(uvMean_t_vae - uMean_t_vae .* vMean_t_vae);

if averageOverX
    U_vae_y      = mean(uMean_t_vae, 2);
    tau_uv_vae_y = mean(tau_uv_vae_x, 2);
    uRMS_vae_y   = mean(uRMS_t_vae, 2);
    vRMS_vae_y   = mean(vRMS_t_vae, 2);
else
    U_vae_y      = uMean_t_vae(:, xIdx);
    tau_uv_vae_y = tau_uv_vae_x(:, xIdx);
    uRMS_vae_y   = uRMS_t_vae(:, xIdx);
    vRMS_vae_y   = vRMS_t_vae(:, xIdx);
end

U_vae_y      = U_vae_y(:);
tau_uv_vae_y = tau_uv_vae_y(:);
uRMS_vae_y   = uRMS_vae_y(:);
vRMS_vae_y   = vRMS_vae_y(:);

fprintf('Computed beta-VAE U(y) and avg(-u''v'')\n');

%% ----------- Reorder y if needed -----------

if y_raw(1) > y_raw(end) && U_y(1) > U_y(end)
    y_ord        = flip(y_raw(:));
    U_y          = flip(U_y);
    U_pod_y      = flip(U_pod_y);
    U_vae_y      = flip(U_vae_y);
    tau_uv_raw_y = flip(tau_uv_raw_y);
    tau_uv_pod_y = flip(tau_uv_pod_y);
    tau_uv_vae_y = flip(tau_uv_vae_y);
    uRMS_raw_y   = flip(uRMS_raw_y);
    vRMS_raw_y   = flip(vRMS_raw_y);
    uRMS_pod_y   = flip(uRMS_pod_y);
    vRMS_pod_y   = flip(vRMS_pod_y);
    uRMS_vae_y   = flip(uRMS_vae_y);
    vRMS_vae_y   = flip(vRMS_vae_y);
else
    y_ord        = y_raw(:);
    U_y          = flip(U_y);
    U_pod_y      = flip(U_pod_y);
    U_vae_y      = flip(U_vae_y);
    tau_uv_raw_y = flip(tau_uv_raw_y);
    tau_uv_pod_y = flip(tau_uv_pod_y);
    tau_uv_vae_y = flip(tau_uv_vae_y);
    uRMS_raw_y   = flip(uRMS_raw_y);
    vRMS_raw_y   = flip(vRMS_raw_y);
    uRMS_pod_y   = flip(uRMS_pod_y);
    vRMS_pod_y   = flip(vRMS_pod_y);
    uRMS_vae_y   = flip(uRMS_vae_y);
    vRMS_vae_y   = flip(vRMS_vae_y);
end

%% ----------- Define wall-based coordinate -----------
% wall -> y_plot = 0
% centerline -> y_plot = 1
y_wall = y_ord - min(y_ord);
H = max(y_wall);
y_plot = y_wall / H;

%% ----------- Compute wall units -----------
U_plus      = U_y / u_tau;
U_pod_plus  = U_pod_y / u_tau;
U_vae_plus  = U_vae_y / u_tau;

y_plus = y_wall * u_tau / nu;

%% ----------- RMS fluctuation profiles in wall units -----------
uRMS_raw_plus = uRMS_raw_y / u_tau;
vRMS_raw_plus = vRMS_raw_y / u_tau;

uRMS_pod_plus = uRMS_pod_y / u_tau;
vRMS_pod_plus = vRMS_pod_y / u_tau;

uRMS_vae_plus = uRMS_vae_y / u_tau;
vRMS_vae_plus = vRMS_vae_y / u_tau;


%% ----------- Reynolds shear stress in wall units -----------
tau_uv_raw_plus = tau_uv_raw_y / (u_tau^2);
tau_uv_pod_plus = tau_uv_pod_y / (u_tau^2);
tau_uv_vae_plus = tau_uv_vae_y / (u_tau^2);

%% ----------- Compute Karman measure Pi(y+) = y+ dU+/dy+ -----------

% Numerical derivative with respect to y+
dUdy_raw = gradient(U_plus, y_plus);
dUdy_pod = gradient(U_pod_plus, y_plus);
dUdy_vae = gradient(U_vae_plus, y_plus);

% Karman measure
Pi_raw = y_plus .* dUdy_raw;
Pi_pod = y_plus .* dUdy_pod;
Pi_vae = y_plus .* dUdy_vae;

% Reference value 1/kappa
kappa = 0.387;
Pi_ref = 1 / kappa;

%% ----------- Console summary -----------
fprintf('\n========== PROFILE SUMMARY ==========\n');
fprintf('u_tau = %.6f\n', u_tau);
fprintf('nu    = %.6e\n', nu);
fprintf('Ny    = %d\n', Ny);
fprintf('Nx    = %d\n', Nx);
fprintf('Nt    = %d\n', Nt);
fprintf('POD rank used = %d\n', rPOD);
fprintf('y_plot range = [%.6f, %.6f]\n', min(y_plot), max(y_plot));
fprintf('y_plus range = [%.6f, %.6f]\n', min(y_plus), max(y_plus));
fprintf('Profiles computed successfully.\n');
fprintf('=====================================\n\n');

%% ----------- Plot 1: U(y) -----------
figure('Name','Mean streamwise velocity profile U(y)','Color','w');
plot(y_plot, U_y, '-', 'LineWidth', 1.8); hold on;
plot(y_plot, U_pod_y, '--', 'LineWidth', 1.8);
plot(y_plot, U_vae_y, '-.', 'LineWidth', 1.8);
grid on;
xlabel('y');
ylabel('U(y)');
title('Mean profile U(y)');
legend('Raw','POD','beta-VAE','Location','best');

%% ----------- Plot 2: U+(y+) -----------
figure('Name','Inner-scaled velocity profile U^+(y^+)','Color','w');
semilogx(y_plus, U_plus, '-', 'LineWidth', 1.8); hold on;
semilogx(y_plus, U_pod_plus, '--', 'LineWidth', 1.8);
semilogx(y_plus, U_vae_plus, '-.', 'LineWidth', 1.8);
grid on;
xlabel('y^+');
ylabel('U^+');
title('Inner scaling U^+(y^+)');
legend('Raw','POD','beta-VAE','Location','best');

%% ----------- Plot 3: Karman measure Pi(y+) -----------
figure('Name','Karman measure','Color','w');
semilogx(y_plus, Pi_raw, '-',  'LineWidth', 1.8); hold on;
semilogx(y_plus, Pi_pod, '--', 'LineWidth', 1.8);
semilogx(y_plus, Pi_vae, '-.', 'LineWidth', 1.8);
yline(Pi_ref, ':k', 'LineWidth', 1.5);
ylim([0 6]);

grid on;
xlabel('y^+');
ylabel('\Pi = y^+ dU^+/dy^+');
title('Karman measure');
legend('Raw','POD','beta-VAE','1/\kappa','Location','best');

%% ----------- Plot 4: Reynolds shear stress profile -----------
figure('Name','Reynolds shear stress profile','Color','w');

% --- Raw (circles) ---
plot(y_plot, tau_uv_raw_plus, 'o', 'LineStyle','none', 'MarkerSize', 4, 'LineWidth', 1.8, 'MarkerIndices', 1:2:length(y_plot)); hold on;

% --- POD (squares) ---
plot(y_plot, tau_uv_pod_plus, 's', 'LineStyle','none', 'MarkerSize', 4, 'LineWidth', 1.8, 'MarkerIndices', 1:2:length(y_plot));

% --- beta-VAE (triangles) ---
plot(y_plot, tau_uv_vae_plus, '^', 'LineStyle','none', 'MarkerSize', 4, 'LineWidth', 1.8, 'MarkerIndices', 1:2:length(y_plot));

% --- Diagonal line (keep as line) ---
y_diag = linspace(0,1,100);
tau_diag = -1 + y_diag;

plot(y_diag, tau_diag, 'k--', 'LineWidth', 0.5);

% --- Formatting ---w w
grid on;
xlabel('y/h');
ylabel('$\overline{u''v''}^+$','Interpreter','latex');
title('Reynolds shear stress profile');

legend('Raw','POD','beta-VAE','Linear law','Location','best');

%% ----------- Plot 5: RMS fluctuation profiles vs y/h -----------
figure('Name','RMS fluctuation profiles','Color','w');
plot(y_plot, uRMS_raw_plus, '-',  'LineWidth', 1.8); hold on;
plot(y_plot, uRMS_pod_plus, '--', 'LineWidth', 1.8);
plot(y_plot, uRMS_vae_plus, '-.', 'LineWidth', 1.8);

plot(y_plot, vRMS_raw_plus, ':',  'LineWidth', 1.8);
plot(y_plot, vRMS_pod_plus, 'o',  'LineStyle','none', 'MarkerSize', 5, 'MarkerIndices', 1:10:length(y_plot));
plot(y_plot, vRMS_vae_plus, 's',  'LineStyle','none', 'MarkerSize', 5, 'MarkerIndices', 1:10:length(y_plot));

grid on;
xlabel('y/h');
ylabel('u''_{rms}^+, v''_{rms}^+');
title('RMS fluctuation profiles');
legend('u''_{rms} raw','u''_{rms} POD','u''_{rms} \beta-VAE', ...
       'v''_{rms} raw','v''_{rms} POD','v''_{rms} \beta-VAE', ...
       'Location','best');

%% ----------- Plot 6: RMS fluctuation profiles vs y+ -----------
valid = y_plus > 0;

figure('Name','RMS fluctuation profiles in wall units','Color','w');
semilogx(y_plus(valid), uRMS_raw_plus(valid), '-',  'LineWidth', 1.8); hold on;
semilogx(y_plus(valid), uRMS_pod_plus(valid), '--', 'LineWidth', 1.8);
semilogx(y_plus(valid), uRMS_vae_plus(valid), '-.', 'LineWidth', 1.8);

semilogx(y_plus(valid), vRMS_raw_plus(valid), ':',  'LineWidth', 1.8);
semilogx(y_plus(valid), vRMS_pod_plus(valid), 'o',  'LineStyle','none', 'MarkerSize', 5);
semilogx(y_plus(valid), vRMS_vae_plus(valid), 's',  'LineStyle','none', 'MarkerSize', 5);

grid on;
xlabel('y^+');
ylabel('u''_{rms}^+, v''_{rms}^+');
title('RMS fluctuation profiles in wall units');
legend('u''_{rms} raw','u''_{rms} POD','u''_{rms} \beta-VAE', ...
       'v''_{rms} raw','v''_{rms} POD','v''_{rms} \beta-VAE', ...
       'Location','best');

%% ========================== FUNCTIONS ==========================

function Xc = centerCropSSCB(X, Ny, Nx)
% Center-crop dlarray [H,W,C,B] -> [Ny,Nx,C,B]

sz = size(X);
H = sz(1);
W = sz(2);

if H == Ny && W == Nx
    Xc = X;
    return;
end

r0 = floor((H - Ny)/2) + 1;
c0 = floor((W - Nx)/2) + 1;
r1 = r0 + Ny - 1;
c1 = c0 + Nx - 1;

r0 = max(1, r0);
c0 = max(1, c0);
r1 = min(H, r1);
c1 = min(W, c1);

Xc = X(r0:r1, c0:c1, :, :);

sz2 = size(Xc);
if sz2(1) ~= Ny || sz2(2) ~= Nx
    Xc = Xc(1:min(Ny,sz2(1)), 1:min(Nx,sz2(2)), :, :);
end
end