# HVAC output column legend

This file explains the names of the columns exported to `hvac_stage_results.csv`.

## Building columns

- `building_Q_HC`: net heat need of the zone, positive in heating and negative in cooling.
- `building_Q_H`: heating load of the building.
- `building_Q_C`: cooling load of the building.
- `building_T_op0`: initial operative temperature used by the building calculation.
- `building_T_air`: indoor air temperature.
- `building_T_op`: indoor operative temperature.
- `building_T_ext`: outdoor temperature.

## HVAC system columns

- `hvac_Q_h(kWh)`: heat need entering the HVAC system in the current step.
- `hvac_QH_em_i_in(kWh)`: heat required from the emission subsystem.
- `hvac_QH_dis_i_req(kWh)`: heat required by the distribution subsystem.
- `hvac_QH_dis_i_in(kWh)`: heat entering the distribution subsystem after losses and recovery.
- `hvac_QH_gen_out(kWh)`: useful heat delivered by the generator.
- `hvac_EHW_gen_in(kWh)`: energy input to the generator.
- `hvac_EHW_gen_aux(kWh)`: auxiliary electricity of the generator.
- `hvac_QW_gen_i_ls_rbl_H(kWh)`: share of the generator losses recoverable as heat.
- `hvac_Q_w_dis_i_ls(kWh)`: distribution heat losses.
- `hvac_Q_w_dis_i_aux(kWh)`: distribution auxiliary energy.
- `hvac_Q_w_dis_i_ls_rbl_H(kWh)`: recoverable share of the distribution losses.
- `hvac_ΦH_em_eff(kW)`: effective emission heat output.
- `hvac_θH_em_flow(°C)`: emission-side flow temperature.
- `hvac_θH_em_ret(°C)`: emission-side return temperature.
- `hvac_θH_dis_flw(°C)`: distribution-side flow temperature.
- `hvac_θH_dis_ret(°C)`: distribution-side return temperature.
- `hvac_θX_gen_cr_flw(°C)`: flow temperature of the primary/generator circuit.
- `hvac_θX_gen_cr_ret(°C)`: return temperature of the primary/generator circuit.
- `hvac_V_H_em_eff(m3/h)`: effective volume flow on the emission side.
- `hvac_V_H_dis(m3/h)`: volume flow on the distribution side.
- `hvac_V_H_gen(m3/h)`: volume flow on the generator side.
- `hvac_efficiency_gen(%)`: generator efficiency.
- `hvac_emission_calculation_mode`: calculation mode used for the emission block.

## Note

Columns with the `building_` prefix come from the building simulation.
Columns with the `hvac_` prefix come from the emission, distribution and generation flow.
