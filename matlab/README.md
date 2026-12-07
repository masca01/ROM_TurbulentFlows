# MATLAB code of the MMAE 513 project

POD and β-VAE comparison on three flows (Chapter 4 of the thesis), written for the
MMAE 513 *Turbulent Flows* course project (Spring 2026) and copied here unchanged.

| Files | What they do |
|---|---|
| `POD_cylinder.m`, `PODRe160.m`, `POD_channel.m`, `POD_channelEdge.m`, `POD_box.m` | POD of the cylinder wake (Re 100 and 160), the channel planes and the isotropic plane |
| `betaVAE.m`, `betaVAE_channel.m`, `betaVAE_channelEdge.m`, `betaVAE_box.m` | β-VAE training for each flow |
| `trained_betaVAE.m`, `evalBetaVAE.m` | load a trained network and evaluate it |
| `compareMethods*.m`, `plotModesLatent.m`, `channelFlow_VelocityProfile.m` | POD vs β-VAE comparison: energy, modes, latent correlation, U+ and Reynolds shear stress, spectra and PDF |
| `plotRawChannelData.m`, `plotRawBoxData.m` | plots of the raw JHTDB data |
| `easyTransformer.m` | latent-space Transformer test (not used in the thesis) |

The scripts expect the data in `ROM_TurbulentFlows_DATA/` two folders up from this one, as in
the original project layout; the data and the trained networks (`.mat`) are not in the repository.
