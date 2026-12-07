%% ============================================================
% Plot raw data statistics for BOX (ISOTROPIC) TURBULENCE x-z plane
%
% BOX turbulence is homogeneous and isotropic — there is no wall,
% so wall units and velocity profiles do not apply. Instead this
% script computes and plots:
%
%   Figure 1 : Raw snapshots of u, v and w at selected time steps
%   Figure 2 : Homogeneity check — u_rms, v_rms, w_rms maps + isotropy ratios
%   Figure 3 : Spatially-averaged RMS vs time  (stationarity check)
%   Figure 4 : 1D energy spectrum E(k) from FFT (u, v, w + total)
%   Figure 5 : Velocity PDFs of u', v', w' fluctuations
%
% Input (selected via uigetfile):
%   U  : [Nt, Nz, Nx, 3]  single  (u,v,w)
%   plus x_points [1xNx], z_points [1xNz], times [1xNt]
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% ----------- User parameters -----------
tList    = [1 50 100 200];
nBins    = 80;
nEvalRMS = 200;

%% ----------- Locate data folder -----------
currentFile = mfilename('fullpath');
codeFolder  = fileparts(currentFile);
root2Up     = fileparts(fileparts(codeFolder));
dataFolder  = fullfile(root2Up, 'ROM_TurbulentFlows_DATA');

%% ----------- Load BOX data -----------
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
    error('File only has UW (2 components). This script requires all 3 components (U field).');
else
    error('File must contain U of size [Nt,Nz,Nx,3].');
end

[Nt, Nz, Nx, ~] = size(V);

if isfield(S, 'times')
    times = S.times(:)';
else
    times = (1:Nt)';
end

fprintf('BOX data: Nt=%d, Nz=%d, Nx=%d\n', Nt, Nz, Nx);

uAll = double(V(:,:,:,1));
vAll = double(V(:,:,:,2));
wAll = double(V(:,:,:,3));

clear V S

[Xg, Zg] = meshgrid(x, z);
dx = mean(diff(x));
dz = mean(diff(z));

%% ----------- Time-averaged mean fields -----------
uMean = squeeze(mean(uAll, 1));
vMean = squeeze(mean(vAll, 1));
wMean = squeeze(mean(wAll, 1));
fprintf('Time-averaged fields computed.\n');

%% ----------- Fluctuation fields -----------
uFluc = uAll - reshape(uMean, 1, Nz, Nx);
vFluc = vAll - reshape(vMean, 1, Nz, Nx);
wFluc = wAll - reshape(wMean, 1, Nz, Nx);

%% ----------- RMS fluctuation maps -----------
uRMS = squeeze(sqrt(mean(uFluc.^2, 1)));
vRMS = squeeze(sqrt(mean(vFluc.^2, 1)));
wRMS = squeeze(sqrt(mean(wFluc.^2, 1)));
fprintf('RMS fluctuation maps computed.\n');

%% ----------- Spatially-averaged RMS vs time -----------
stride  = max(1, floor(Nt / nEvalRMS));
evalIdx = 1:stride:Nt;

uRMS_t = zeros(numel(evalIdx), 1);
vRMS_t = zeros(numel(evalIdx), 1);
wRMS_t = zeros(numel(evalIdx), 1);

for ii = 1:numel(evalIdx)
    t = evalIdx(ii);
    uRMS_t(ii) = sqrt(mean(uFluc(t,:,:).^2, 'all'));
    vRMS_t(ii) = sqrt(mean(vFluc(t,:,:).^2, 'all'));
    wRMS_t(ii) = sqrt(mean(wFluc(t,:,:).^2, 'all'));
end
fprintf('RMS vs time computed (%d snapshots).\n', numel(evalIdx));

%% ----------- 1D energy spectrum from FFT -----------
Nfft   = Nx;
kx_all = (0:Nfft-1) / (Nfft * dx);
kx_pos = kx_all(1:floor(Nfft/2)+1);
Nk     = numel(kx_pos);

Eu_kx = zeros(Nk, 1);
Ev_kx = zeros(Nk, 1);
Ew_kx = zeros(Nk, 1);

for t = 1:Nt
    uMat = squeeze(uFluc(t,:,:));
    vMat = squeeze(vFluc(t,:,:));
    wMat = squeeze(wFluc(t,:,:));

    Fu = fft(uMat, Nfft, 2) / Nfft;
    Fv = fft(vMat, Nfft, 2) / Nfft;
    Fw = fft(wMat, Nfft, 2) / Nfft;

    Pu = abs(Fu(:,1:Nk)).^2;
    Pv = abs(Fv(:,1:Nk)).^2;
    Pw = abs(Fw(:,1:Nk)).^2;

    Pu(:,2:end-1) = 2*Pu(:,2:end-1);
    Pv(:,2:end-1) = 2*Pv(:,2:end-1);
    Pw(:,2:end-1) = 2*Pw(:,2:end-1);

    Eu_kx = Eu_kx + mean(Pu, 1).';
    Ev_kx = Ev_kx + mean(Pv, 1).';
    Ew_kx = Ew_kx + mean(Pw, 1).';
end

Eu_kx = Eu_kx / Nt;
Ev_kx = Ev_kx / Nt;
Ew_kx = Ew_kx / Nt;
E_kx  = Eu_kx + Ev_kx + Ew_kx;

fprintf('1D energy spectrum computed.\n');

%% ====================== FIGURES ======================

nLevels = 80;

%% ----------- Figure 1: Raw snapshots (u, v, w) -----------
tList = unique(max(1, min(Nt, round(tList))));
nSnap = numel(tList);

figure('Name','Raw snapshots — u, v, w','Color','w');
tiledlayout(3, nSnap, "Padding","compact","TileSpacing","compact");

for ii = 1:nSnap
    t = tList(ii);
    nexttile;
    contourf(Xg, Zg, squeeze(uAll(t,:,:)), nLevels, 'LineColor','none'); colorbar
    axis equal tight; xlabel('x'); ylabel('z');
    title(sprintf('u, t=%d', t));
end

for ii = 1:nSnap
    t = tList(ii);
    nexttile;
    contourf(Xg, Zg, squeeze(vAll(t,:,:)), nLevels, 'LineColor','none'); colorbar
    axis equal tight; xlabel('x'); ylabel('z');
    title(sprintf('v, t=%d', t));
end

for ii = 1:nSnap
    t = tList(ii);
    nexttile;
    contourf(Xg, Zg, squeeze(wAll(t,:,:)), nLevels, 'LineColor','none'); colorbar
    axis equal tight; xlabel('x'); ylabel('z');
    title(sprintf('w, t=%d', t));
end

sgtitle('BOX turbulence — raw snapshots (u, v, w)');

%% ----------- Figure 2: Homogeneity and isotropy check -----------
isoRatio_uw = uRMS ./ max(wRMS, 1e-12);
isoRatio_vw = vRMS ./ max(wRMS, 1e-12);

figure('Name','Homogeneity and isotropy check','Color','w');
tiledlayout(2, 3, "Padding","compact","TileSpacing","compact");

nexttile; contourf(Xg, Zg, uRMS, nLevels, 'LineColor','none'); colorbar
axis equal tight; xlabel('x'); ylabel('z'); title("u'_{rms}(x,z)");

nexttile; contourf(Xg, Zg, vRMS, nLevels, 'LineColor','none'); colorbar
axis equal tight; xlabel('x'); ylabel('z'); title("v'_{rms}(x,z)");

nexttile; contourf(Xg, Zg, wRMS, nLevels, 'LineColor','none'); colorbar
axis equal tight; xlabel('x'); ylabel('z'); title("w'_{rms}(x,z)");

nexttile; contourf(Xg, Zg, isoRatio_uw, nLevels, 'LineColor','none'); colorbar
axis equal tight; xlabel('x'); ylabel('z');
title("u'_{rms}/w'_{rms}  (ideal = 1)");

nexttile; contourf(Xg, Zg, isoRatio_vw, nLevels, 'LineColor','none'); colorbar
axis equal tight; xlabel('x'); ylabel('z');
title("v'_{rms}/w'_{rms}  (ideal = 1)");

sgtitle('Homogeneity check — uniform fields confirm HIT; ratios \approx 1 confirm isotropy');

%% ----------- Figure 3: Spatially-averaged RMS vs time -----------
figure('Name','Spatially-averaged RMS vs time','Color','w');
plot(evalIdx, uRMS_t, '-',  'LineWidth', 1.5); hold on;
plot(evalIdx, vRMS_t, '--', 'LineWidth', 1.5);
plot(evalIdx, wRMS_t, ':',  'LineWidth', 1.5);
grid on;
xlabel('Time index');
ylabel("RMS  (spatially averaged)");
title('RMS fluctuation stationarity check — BOX turbulence');
legend("u'_{rms}", "v'_{rms}", "w'_{rms}", 'Location','best');

%% ----------- Figure 4: 1D energy spectrum -----------
valid   = kx_pos > 0;
k_valid = kx_pos(valid);
E_valid = E_kx(valid);

kRef_idx = max(1, round(numel(k_valid) / 4));
C_ref    = E_valid(kRef_idx) * k_valid(kRef_idx)^(5/3);
E_ref    = C_ref * k_valid.^(-5/3);

figure('Name','1D energy spectrum','Color','w');
loglog(k_valid, E_valid,           '-',  'LineWidth', 1.8); hold on;
loglog(k_valid, Eu_kx(valid),      '--', 'LineWidth', 1.5);
loglog(k_valid, Ev_kx(valid),      '-.',  'LineWidth', 1.5);
loglog(k_valid, Ew_kx(valid),      ':',  'LineWidth', 1.5);
loglog(k_valid, E_ref,             'k--','LineWidth', 1.0);
grid on;
xlabel('k_x  (wavenumber)');
ylabel('E(k_x)');
title('1D energy spectrum along x — BOX turbulence');
legend("E_{uvw}(k_x)", "E_u(k_x)", "E_v(k_x)", "E_w(k_x)", 'k^{-5/3}', 'Location','best');

%% ----------- Figure 5: Velocity PDFs -----------
uFluc_vec = uFluc(:);
vFluc_vec = vFluc(:);
wFluc_vec = wFluc(:);

[nu_pdf, ue] = histcounts(uFluc_vec, nBins, 'Normalization','pdf');
[nv_pdf, ve] = histcounts(vFluc_vec, nBins, 'Normalization','pdf');
[nw_pdf, we] = histcounts(wFluc_vec, nBins, 'Normalization','pdf');

uc = 0.5*(ue(1:end-1) + ue(2:end));
vc = 0.5*(ve(1:end-1) + ve(2:end));
wc = 0.5*(we(1:end-1) + we(2:end));

u_std   = std(uFluc_vec);
v_std   = std(vFluc_vec);
w_std   = std(wFluc_vec);

u_gauss = exp(-0.5*(uc/u_std).^2) / (u_std*sqrt(2*pi));
v_gauss = exp(-0.5*(vc/v_std).^2) / (v_std*sqrt(2*pi));
w_gauss = exp(-0.5*(wc/w_std).^2) / (w_std*sqrt(2*pi));

figure('Name','Velocity fluctuation PDFs','Color','w');
tiledlayout(1, 3, "Padding","compact","TileSpacing","compact");

nexttile;
semilogy(uc, nu_pdf, 'LineWidth', 1.5); hold on;
semilogy(uc, u_gauss, 'k--', 'LineWidth', 1.2);
grid on; xlabel("u'"); ylabel('PDF');
title("PDF of u' fluctuations");
legend('Data','Gaussian','Location','best');
xlim([uc(1) uc(end)]);
ylim([min(nu_pdf(nu_pdf>0))*0.5, max(nu_pdf)*2]);

nexttile;
semilogy(vc, nv_pdf, 'LineWidth', 1.5); hold on;
semilogy(vc, v_gauss, 'k--', 'LineWidth', 1.2);
grid on; xlabel("v'"); ylabel('PDF');
title("PDF of v' fluctuations");
legend('Data','Gaussian','Location','best');
xlim([vc(1) vc(end)]);
ylim([min(nv_pdf(nv_pdf>0))*0.5, max(nv_pdf)*2]);

nexttile;
semilogy(wc, nw_pdf, 'LineWidth', 1.5); hold on;
semilogy(wc, w_gauss, 'k--', 'LineWidth', 1.2);
grid on; xlabel("w'"); ylabel('PDF');
title("PDF of w' fluctuations");
legend('Data','Gaussian','Location','best');
xlim([wc(1) wc(end)]);
ylim([min(nw_pdf(nw_pdf>0))*0.5, max(nw_pdf)*2]);

sgtitle('Velocity fluctuation PDFs — BOX turbulence');

%% ----------- Console summary -----------
uRMS_global = mean(uRMS(:));
vRMS_global = mean(vRMS(:));
wRMS_global = mean(wRMS(:));
TKE         = 0.5 * (uRMS_global^2 + vRMS_global^2 + wRMS_global^2);

fprintf('\n========== BOX TURBULENCE SUMMARY ==========\n');
fprintf('File  : %s\n', inFile);
fprintf('Nt=%d | Nz=%d | Nx=%d\n', Nt, Nz, Nx);
fprintf('x range: [%.4f, %.4f]  dx=%.4f\n', min(x), max(x), dx);
fprintf('z range: [%.4f, %.4f]  dz=%.4f\n', min(z), max(z), dz);
fprintf('Global u_rms              : %.6f\n', uRMS_global);
fprintf('Global v_rms              : %.6f\n', vRMS_global);
fprintf('Global w_rms              : %.6f\n', wRMS_global);
fprintf('Turbulent kinetic energy  : %.6f  (0.5*(u^2+v^2+w^2))\n', TKE);
fprintf('Isotropy ratio u_rms/w_rms: %.4f  (ideal = 1.0)\n', uRMS_global/max(wRMS_global,1e-12));
fprintf('Isotropy ratio v_rms/w_rms: %.4f  (ideal = 1.0)\n', vRMS_global/max(wRMS_global,1e-12));
fprintf('=============================================\n\n');
