# Current research status

## PFLOTRAN and pump interference

The [runner](../examples/pflotran_5080/README.md) generates two- or three-pump
layouts and checks the final HDF5 output. At 27.5 years, the homogeneous IPVS
case with two pumps 100 m apart gave a pump-region RMSE of 0.003519 °C and
a maximum difference of 0.009806 °C for 192 × 160 versus 384 × 320 cells.
Wall times were 27.445 and 243.477 seconds. These are reported measurements
for one layout. The [domain-size study](../examples/pflotran_5080/domains.md)
tests smaller domains and sensitivity to heterogeneous permeability.

[check_layouts.py](../examples/paired_pce_5080/check_layouts.py) tests the sensitivity
of 5080 predictions to crop size and local permeability changes. It replaces the
archived pump masks. The archived temperatures therefore cannot score these layouts.

## Paired polynomial chaos pilot

The [paired study](../examples/paired_pce_5080/README.md) uses RUN_1 for fitting,
RUN_2 for validation and RUN_4 for testing within the 5080 Perlin archive.
These identifiers also occur in other datasets. Always identify the archive
alongside the RUN number.

The correction fits the signed PFLOTRAN minus 5080 discrepancy for 20 paired
training regions. The held-out RUN_4 temperature RMSE across the downstream
windows was 0.632 °C for 5080 alone and 0.661 °C for the combined expansion.
After conditioning on one pump-cell permeability, 72 of 87 regional mean
temperatures fell in the nominal 90% intervals. The regions share one simulation
within each run. These figures cannot establish calibration at a fixed site.

## Permeability and temperature studies

- [Measured boreholes](workbook_study.md) and the [well copula pilot](../examples/RUN4_Well_copula/README.md)
  model uncertainty between observations. See [registration](borehole_locations.md)
  for assumptions about which measurements belong to a RUN.
- The [active comparison](random_k_checkpoint_comparison.md) uses releases 5082
  and 5080. [5081](https://github.com/TorbenAdelhelm/Masterthesis/blob/archive/docs/ddunet5081.md) is a separate archived DDU-Net experiment.
- [Controlled synthetic studies](controlled_field_benchmark.md) test statistical
  coverage against hidden synthetic truths. [Historical recovery](historical_run_recovery.md)
  uses simulator outputs associated with their original inputs.
- The [analysis browser](study_browser.md) supports saved ensembles, regional
  questions and [input screening](output_targeted_input_influence.md). A
  [localized perturbation](localized_input_scan.md) tests response to a specified
  change. Its score depends on the perturbation law and the chosen output area.

See the [experiment history](https://github.com/TorbenAdelhelm/Masterthesis/blob/archive/docs/experiment_history.md) for prior results, validation
scope and development notes. The [command reference](workflow_reference.md)
contains the longer reproduction instructions.
