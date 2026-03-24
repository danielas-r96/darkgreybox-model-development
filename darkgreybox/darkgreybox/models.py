import pandas as pd
import numpy as np

from darkgreybox.base_model import DarkGreyModel, DarkGreyModelResult

class TiTeThRia(DarkGreyModel):
    '''
    A DarkGrey Model representing a TiTeThRia RC-equivalent circuit
    '''

    def model(self, params, X):
        num_rec = len(X['Ta'])

        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)
        Th = np.zeros(num_rec)

        # alias these params/X so that the differential equations look pretty
        Ti[0] = params['Ti0']
        Te[0] = params['Te0']
        Th[0] = params['Th0']

        Rie = params['Rie'].value
        Rea = params['Rea'].value
        Rih = params['Rih'].value
        Ria = params['Ria'].value

        Ci = max(params["Ci"].value, 1e-6)
        Ce = max(params["Ce"].value, 1e-6)

        Ch = params['Ch'].value

        Ta = X['Ta']
        Ph = X['Ph']

        for i in range(1, num_rec):

            # the model equations
            dTi = ((Te[i-1] - Ti[i-1]) / (Rie * Ci) + (Th[i-1] - Ti[i-1]) / (Rih * Ci) +
                   (Ta[i-1] - Ti[i-1]) / (Ria * Ci)) * self.rec_duration
            dTe = ((Ti[i-1] - Te[i-1]) / (Rie * Ce) + (Ta[i-1] - Te[i-1]) / (Rea * Ce)) * self.rec_duration
            dTh = ((Ti[i-1] - Th[i-1]) / (Rih * Ch) + (Ph[i-1]) / (Ch)) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe
            Th[i] = Th[i-1] + dTh

        return DarkGreyModelResult(Ti, X, params, {'Ti': Ti, 'Te': Te, 'Th': Th})


class TiTeTh(DarkGreyModel):
    '''
    A DarkGrey Model representing a TiTeTh RC-equivalent circuit
    '''

    def model(self, params, X):
        num_rec = len(X['Ta'])

        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)
        Th = np.zeros(num_rec)

        # alias these params/X so that the differential equations look pretty
        Ti[0] = params['Ti0']
        Te[0] = params['Te0']
        Th[0] = params['Th0']

        Rie = params['Rie'].value
        Rea = params['Rea'].value
        Rih = params['Rih'].value

        Ci = params['Ci'].value
        Ce = params['Ce'].value
        Ch = params['Ch'].value

        Ta = X['Ta']
        Ph = X['Ph']

        for i in range(1, num_rec):

            # the model equations
            dTi = ((Te[i-1] - Ti[i-1]) / (Rie * Ci) + (Th[i-1] - Ti[i-1]) / (Rih * Ci)) * self.rec_duration
            dTe = ((Ti[i-1] - Te[i-1]) / (Rie * Ce) + (Ta[i-1] - Te[i-1]) / (Rea * Ce)) * self.rec_duration
            dTh = ((Ti[i-1] - Th[i-1]) / (Rih * Ch) + (Ph[i-1]) / (Ch)) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe
            Th[i] = Th[i-1] + dTh

        return DarkGreyModelResult(Ti, X, params, {'Ti': Ti, 'Te': Te, 'Th': Th})


class TiTh(DarkGreyModel):
    '''
    A DarkGrey Model representing a TiTh RC-equivalent circuit
    '''

    def model(self, params, X):
        num_rec = len(X['Ta'])

        Ti = np.zeros(num_rec)
        Th = np.zeros(num_rec)

        # alias these params/X so that the differential equations look pretty
        Ti[0] = params['Ti0']
        Th[0] = params['Th0']

        Rih = params['Rih'].value
        Ria = params['Ria'].value

        Ci = params['Ci'].value
        Ch = params['Ch'].value

        Ta = X['Ta']
        Ph = X['Ph']

        for i in range(1, num_rec):

            # the model equations
            dTi = ((Ta[i-1] - Ti[i-1]) / (Ria * Ci) + (Th[i-1] - Ti[i-1]) / (Rih * Ci)) * self.rec_duration
            dTh = ((Ti[i-1] - Th[i-1]) / (Rih * Ch) + (Ph[i-1]) / (Ch)) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Th[i] = Th[i-1] + dTh

        return DarkGreyModelResult(Ti, X, params, {'Ti': Ti, 'Th': Th})


class TiTe(DarkGreyModel):
    '''
    A DarkGrey Model representing a TiTe RC-equivalent circuit
    '''

    def model(self, params, X):
        num_rec = len(X['Ta'])

        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)

        # alias these params/X so that the differential equations look pretty
        Ti[0] = params['Ti0']
        Te[0] = params['Te0']

        Rie = params['Rie'].value
        Rea = params['Rea'].value

        Ci = params['Ci'].value
        Ce = params['Ce'].value

        Ta = X['Ta']
        Ph = X['Ph']

        for i in range(1, num_rec):

            # the model equations
            dTi = ((Te[i-1] - Ti[i-1]) / (Rie * Ci) + (Ph[i-1]) / (Ci)) * self.rec_duration
            dTe = ((Ti[i-1] - Te[i-1]) / (Rie * Ce) + (Ta[i-1] - Te[i-1]) / (Rea * Ce)) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe

        return DarkGreyModelResult(Ti, X, params, {'Ti': Ti, 'Te': Te})


class Ti(DarkGreyModel):
    '''
    A DarkGrey Model representing a Ti RC-equivalent circuit

    Notes
    -----
    See "Bacher & Madsen (2011) Identifying suitable models for the heat dynamics of buildings.
    Energy and Buildings. 43. 1511-1522. 10.1016/j.enbuild.2011.02.005." for a complete description
    of RC thermal models and the eqiuvalent circuit diagram of Ti.

    ~~~~
    # load data from e.g. pandas
    df = pd.read_csv()

    # assign internal temperature as the measured variable to be fitted to
    y = df['Internal Temperature [˚C]'].values

    # input values that will not change during the fit
    X = {
        'Ph': df['Boiler Power Output [kW]'].values,
        'Ta': df['Outside Air Temperature [˚C]'].values,
    }

    # parameters to be fitted
    # 'value' - initial value
    # 'min' & 'max' - boundaries
    # 'vary' - if false, the parameter will be fixed to its initial value
    params = {
        'Ti0': {'value': y[0], 'vary': False, 'min': 15, 'max': 25},
        'Ci': {'value': 132},
        'Ria': {'value': 1},
    }

    # fit using the Nelder-Mead method
    model = Ti(params, rec_duration=1).fit(X, y, method='nelder')
    ~~~~
    '''

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.ic_param_names = ['Ti0']
        self.rc_param_names = ['Ci', 'Ria']
        self.input_param_names = ['Ta', 'Ph']

    def model(self, params, X):
        '''
        The system of differential equations describing the model

        Parameters
        ----------
        params : `lmfit.Parameters`
            - 'Ti0' : Internal temperature at t(0)
            - 'Ria' : Thermal resistance between internal and ambient
            - 'Ci' : Thermal capacitance of internal
        X : dict
            - 'Ta' : List of ambient temperature values
            - 'Ph' : List of heating system power output values

        Returns
        -------
        Ti : np.array
            Fitted internal temperature values
        '''

        num_rec = len(X['Ta'])

        Ti = np.zeros(num_rec)

        # alias these params/X so that the differential equations look pretty
        Ti[0] = params['Ti0'].value

        Ria = params['Ria'].value
        Ci = params['Ci'].value

        Ta = X['Ta']
        Ph = X['Ph']

        for i in range(1, num_rec):

            # the model equations
            dTi = ((Ta[i-1] - Ti[i-1]) / (Ria * Ci) + (Ph[i-1]) / (Ci)) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi

        return DarkGreyModelResult(Ti, X, params, {'Ti': Ti})

class TiTeQsolar(DarkGreyModel):
    '''
    TiTe model with an additional solar gain input Qsolar.
    '''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # keep consistency with other models
        self.ic_param_names = ['Ti0', 'Te0']
        self.rc_param_names = ['Ci', 'Ce', 'Rie', 'Rea']
        self.input_param_names = ['Ta', 'Ph', 'Qsolar']
        self.extra_param_names = ['alpha_solar']

    def model(self, params, X):
        assert len(X["Ta"]) == len(X["Ph"]) == len(X["Qsolar"]), \
        "Input arrays Ta, Ph, and Qsolar must have the same length"

        num_rec = len(X['Ta'])

        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)

        # initial conditions
        Ti[0] = params['Ti0'].value
        Te[0] = params['Ti0'].value

        # parameters
        Rie = max(float(params["Rie"].value), 1e-12)
        Rea = max(float(params["Rea"].value), 1e-12)
        Ci  = max(float(params["Ci"].value), 1e-12)
        Ce  = max(float(params["Ce"].value), 1e-12)

        alpha_solar = float(params["alpha_solar"].value)
        if not np.isfinite(alpha_solar):
            alpha_solar = 0.0
        alpha_solar = min(max(alpha_solar, 0.0), 1.0)

        # inputs
        Ta = X['Ta']
        Ph = X['Ph']
        Qsolar = X['Qsolar']

        for i in range(1, num_rec):

            dTi = ((Te[i-1] - Ti[i-1]) / (Rie * Ci)
                + (Ph[i-1] + alpha_solar * Qsolar[i-1]) / Ci) * self.rec_duration

            dTe = ((Ti[i-1] - Te[i-1]) / (Rie * Ce)
                + (Ta[i-1] - Te[i-1]) / (Rea * Ce)) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe

            # ---- FAIL-FAST NUMERICAL SAFETY CHECK ----
            if not (np.isfinite(Ti[i]) and np.isfinite(Te[i])):
                raise ValueError(
                    f"Non-finite state at step {i}. "
                    f"Ti={Ti[i]}, Te={Te[i]}, "
                    f"Ci={Ci}, Ce={Ce}, Rie={Rie}, Rea={Rea}, alpha_solar={alpha_solar}"
                )
            
        return DarkGreyModelResult(Ti, X, params, {'Ti': Ti, 'Te': Te})


class TiTeQhcGain(DarkGreyModel):
    """
    Ti–Te grey-box RC model with net zone heat gain input (signed HVAC).

    Inputs:
      Ta     [°C]
      Qhc    [W]  (positive heating, negative cooling)
      Qsolar [W]
      Qequip [W]
      Qocc   [W]
      Qvent  [W]

    Net gain:
      Qint  = Qequip + Qocc
      Qgain = Qhc + Qint + Qvent + Qsolar
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Keep the same interface style as your other models
        self.ic_param_names = ["Ti0", "Te0"]
        self.rc_param_names = ["Ci", "Ce", "Rie", "Rea"]
        self.input_param_names = ["Ta", "Qhc", "Qsolar", "Qequip", "Qocc", "Qvent"]
        self.extra_param_names = []  # no alpha scaling

    def model(self, params, X):
        num_rec = len(X["Ta"])

        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)

        # Initial conditions
        Ti[0] = float(params["Ti0"].value)
        # Stabilization: Te starts equal to Ti0 (matches your previous approach)
        Te[0] = float(params["Ti0"].value)

        # Params
        Rie = float(params["Rie"].value)
        Rea = float(params["Rea"].value)
        Ci  = float(params["Ci"].value)
        Ce  = float(params["Ce"].value)

        # Inputs
        Ta     = X["Ta"]
        Qhc    = X["Qhc"]
        Qsolar = X["Qsolar"]
        Qequip = X["Qequip"]
        Qocc   = X["Qocc"]
        Qvent  = X["Qvent"]

        for i in range(1, num_rec):
            Qint  = Qequip[i-1] + Qocc[i-1]
            Qgain = Qhc[i-1] + Qint + Qvent[i-1] + Qsolar[i-1]

            dTi = (
                (Te[i-1] - Ti[i-1]) / (Rie * Ci)
                + Qgain / Ci
            ) * self.rec_duration

            dTe = (
                (Ti[i-1] - Te[i-1]) / (Rie * Ce)
                + (Ta[i-1] - Te[i-1]) / (Rea * Ce)
            ) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe

        # IMPORTANT: return DarkGreyModelResult, not a dict
        return DarkGreyModelResult(Ti, X, params, {"Ti": Ti, "Te": Te})


class TiTeQgain(DarkGreyModel):
    """
    Legacy single-zone Ti-Te model used by the original indoor-envelope notebooks.

    Inputs:
      Ph     [W]  ideal heating power
      Ta     [°C] outdoor air temperature
      Qsolar [W]
      Qequip [W]
      Qocc   [W]
      Qvent  [W]

    Net gain:
      Qint  = Qequip + Qocc
      Qgain = Ph + Qsolar + Qvent + Qint

    Notes:
      - Te is initialized to Ti0 to match the original notebook runs.
      - The equations intentionally preserve the historical unit convention used
        in the notebooks, even though rec_duration is expressed in hours.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ic_param_names = ["Ti0", "Te0"]
        self.rc_param_names = ["Ci", "Ce", "Rie", "Rea"]
        self.input_param_names = ["Ph", "Ta", "Qsolar", "Qequip", "Qocc", "Qvent"]
        self.extra_param_names = []

    def model(self, params, X):
        Ta = np.asarray(X["Ta"], dtype=float)
        Ph = np.asarray(X["Ph"], dtype=float)
        Qsolar = np.asarray(X["Qsolar"], dtype=float)
        Qequip = np.asarray(X["Qequip"], dtype=float)
        Qocc = np.asarray(X["Qocc"], dtype=float)
        Qvent = np.asarray(X["Qvent"], dtype=float)

        num_rec = len(Ta)
        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)

        Ti[0] = float(params["Ti0"].value)
        Te[0] = float(params["Ti0"].value)

        Rie = max(float(params["Rie"].value), 1e-12)
        Rea = max(float(params["Rea"].value), 1e-12)
        Ci = max(float(params["Ci"].value), 1e-12)
        Ce = max(float(params["Ce"].value), 1e-12)

        for i in range(1, num_rec):
            Qint = Qequip[i - 1] + Qocc[i - 1]
            Qgain = Ph[i - 1] + Qsolar[i - 1] + Qvent[i - 1] + Qint

            dTi = (
                (Te[i - 1] - Ti[i - 1]) / (Rie * Ci)
                + Qgain / Ci
            ) * self.rec_duration

            dTe = (
                (Ti[i - 1] - Te[i - 1]) / (Rie * Ce)
                + (Ta[i - 1] - Te[i - 1]) / (Rea * Ce)
            ) * self.rec_duration

            Ti[i] = Ti[i - 1] + dTi
            Te[i] = Te[i - 1] + dTe

        return DarkGreyModelResult(Ti, X, params, {"Ti": Ti, "Te": Te})


class TiTeQdistQhc(DarkGreyModel):
    """
    Legacy single-zone Ti-Te model with explicit disturbance aggregation and
    HVAC effectiveness scaling, used by the original report-ready notebook.

    Inputs:
      Ta     [°C] outdoor air temperature
      Qhc    [W]  signed HVAC heat (+heating, -cooling)
      Qsolar [W]
      Qequip [W]
      Qocc   [W]
      Qvent  [W]

    Net gain:
      Qint  = Qequip + Qocc
      Qdist = Qsolar + Qvent + Qint
      Qin   = Qdist + beta_hc * Qhc

    Notes:
      - Te is initialized to Ti0 to match the original notebook runs.
      - The equations intentionally preserve the historical unit convention used
        in the notebooks, even though rec_duration is expressed in hours.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ic_param_names = ["Ti0", "Te0"]
        self.rc_param_names = ["Ci", "Ce", "Rie", "Rea"]
        self.input_param_names = ["Ta", "Qhc", "Qsolar", "Qequip", "Qocc", "Qvent"]
        self.extra_param_names = ["beta_hc"]

    def model(self, params, X):
        Ta = np.asarray(X["Ta"], dtype=float)
        Qhc = np.asarray(X["Qhc"], dtype=float)
        Qsolar = np.asarray(X["Qsolar"], dtype=float)
        Qequip = np.asarray(X["Qequip"], dtype=float)
        Qocc = np.asarray(X["Qocc"], dtype=float)
        Qvent = np.asarray(X["Qvent"], dtype=float)

        num_rec = len(Ta)
        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)

        Ti[0] = float(params["Ti0"].value)
        Te[0] = float(params["Ti0"].value)

        Rie = max(float(params["Rie"].value), 1e-12)
        Rea = max(float(params["Rea"].value), 1e-12)
        Ci = max(float(params["Ci"].value), 1e-12)
        Ce = max(float(params["Ce"].value), 1e-12)
        beta_hc = float(params["beta_hc"].value)

        for i in range(1, num_rec):
            Qint = Qequip[i - 1] + Qocc[i - 1]
            Qdist = Qsolar[i - 1] + Qvent[i - 1] + Qint
            Qin = Qdist + beta_hc * Qhc[i - 1]

            dTi = (
                (Te[i - 1] - Ti[i - 1]) / (Rie * Ci)
                + Qin / Ci
            ) * self.rec_duration

            dTe = (
                (Ti[i - 1] - Te[i - 1]) / (Rie * Ce)
                + (Ta[i - 1] - Te[i - 1]) / (Rea * Ce)
            ) * self.rec_duration

            Ti[i] = Ti[i - 1] + dTi
            Te[i] = Te[i - 1] + dTe

        return DarkGreyModelResult(Ti, X, params, {"Ti": Ti, "Te": Te})


class TiTeQgainsQhc(DarkGreyModel):
    """
    Ti–Te grey-box RC model with fully separated gain terms and a solar coupling factor.

    Inputs (time series in X):
      Ta     [°C]   outdoor air temperature
      Qhc    [W]    signed HVAC heat to zone (+ heating, - cooling)
      GHI    [W/m²] Global Horizontal Irradiance signal from weather
      Qequip [W]    equipment gains
      Qocc   [W]    occupancy gains
      Qvent  [W]    ventilation / air-exchange heat term (signed)

    Parameters:
      Ci, Ce [J/K]   effective thermal capacities
      Rie, Rea [K/W] resistances (indoor↔envelope, envelope↔ambient)
      alpha_solar    effective coupling: alpha_solar * GHI → watts into the zone

    Notes:
      - Te is latent and should NOT be in the training CSV.
      - beta_hc omitted (ideal HVAC).
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.ic_param_names = ["Ti0", "Te0"]
        self.rc_param_names = ["Ci", "Ce", "Rie", "Rea"]
        self.input_param_names = ["Ta", "Qhc", "GHI", "Qequip", "Qocc", "Qvent"]
        self.extra_param_names = ["alpha_solar"]

    def model(self, params, X):
        # Robust: X can be a DataFrame, dict-of-lists, etc.
        Ta     = np.asarray(X["Ta"], dtype=float)
        Qhc    = np.asarray(X["Qhc"], dtype=float)
        GHI    = np.asarray(X["GHI"], dtype=float)
        Qequip = np.asarray(X["Qequip"], dtype=float)
        Qocc   = np.asarray(X["Qocc"], dtype=float)
        Qvent  = np.asarray(X["Qvent"], dtype=float)

        num_rec = len(Ta)

        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)

        Ti[0] = float(params["Ti0"].value)
        Te[0] = float(params["Ti0"].value)

        Rie = float(params["Rie"].value)
        Rea = float(params["Rea"].value)
        Ci  = float(params["Ci"].value)
        Ce  = float(params["Ce"].value)

        alpha_solar = float(params["alpha_solar"].value)
        Qsolar = alpha_solar * GHI  # [W]

        for i in range(1, num_rec):
            Q_solar_W = Qsolar[i-1]
            Q_equip_W = Qequip[i-1]
            Q_occ_W   = Qocc[i-1]
            Q_vent_W  = Qvent[i-1]
            Q_hvac_W  = Qhc[i-1]

            dTi = (
                (Te[i-1] - Ti[i-1]) / (Rie * Ci)
                + (Q_hvac_W + Q_solar_W + Q_equip_W + Q_occ_W + Q_vent_W) / Ci
            ) * self.rec_duration

            dTe = (
                (Ti[i-1] - Te[i-1]) / (Rie * Ce)
                + (Ta[i-1] - Te[i-1]) / (Rea * Ce)
            ) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe

        return DarkGreyModelResult(Ti, X, params, {"Ti": Ti, "Te": Te})


class TiTeQgainsQhcSolLagVent(DarkGreyModel):
    """
    Ti–Te grey-box RC model with:
      - Qhc        [W]    signed HVAC sensible heat to zone (+heat, -cool)
      - GHI        [W/m²] weather irradiance signal
      - Qequip     [W]    equipment gains
      - Qocc       [W]    occupancy gains
      - sf_volflow [L/s]  supply ventilation volume flow (AHU_FLOWS.prn)
      - Ta         [°C]   outdoor air temperature

    Solar is applied through a *first-order lag* state Qsol_eff [W]:
        dQsol_eff/dt = (alpha_solar*GHI - Qsol_eff) / tau_sol

    Ventilation sensible load is computed inside the model using *model Ti*:
        Qvent = rho*cp*Vdot*(Ta - Ti)
        where Vdot = sf_volflow * 1e-3  [m³/s]

    Notes:
      - This uses Ta as the supply temperature (appropriate if heat recovery is off
        and supply ≈ outdoor). If you later add AHU supply temperature, you can
        replace Ta with Tsup in the Qvent expression.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.ic_param_names = ["Ti0", "Te0", "Qsol0"]
        self.rc_param_names = ["Ci", "Ce", "Rie", "Rea"]
        # Order matters if X is passed as a raw ndarray
        self.input_param_names = ["Ta", "Qhc", "GHI", "sf_volflow", "Qequip", "Qocc"]
        self.extra_param_names = ["alpha_solar", "tau_sol"]

    def model(self, params, X):
        import numpy as np
        import pandas as pd

        # --- Robust input extraction (DataFrame / dict / ndarray) ---
        def _col(name, idx):
            if isinstance(X, pd.DataFrame):
                return np.asarray(X[name], dtype=float)
            if isinstance(X, dict):
                return np.asarray(X[name], dtype=float)
            # assume ndarray-like
            return np.asarray(X[:, idx], dtype=float)

        Ta        = _col("Ta", 0)
        Qhc       = _col("Qhc", 1)
        GHI       = _col("GHI", 2)
        sf_volflow = _col("sf_volflow", 3)  # L/s
        Qequip = _col("Qequip", 4)
        Qocc   = _col("Qocc", 5)


        n = len(Ta)

        Ti = np.zeros(n, dtype=float)
        Te = np.zeros(n, dtype=float)
        Qsol_eff = np.zeros(n, dtype=float)  # solar "stored"/filtered state in W

        # ICs
        Ti[0] = float(params["Ti0"].value)
        Te[0] = float(params["Te0"].value)
        Qsol_eff[0] = float(params.get("Qsol0", 0.0).value if "Qsol0" in params else 0.0)

        # params
        Rie = float(params["Rie"].value)
        Rea = float(params["Rea"].value)
        Ci  = float(params["Ci"].value)
        Ce  = float(params["Ce"].value)
        alpha_solar = float(params["alpha_solar"].value)

        tau_sol = float(params["tau_sol"].value) if "tau_sol" in params else 3600.0
        tau_sol = max(tau_sol, 1e-6)

        # constants for vent calc
        rho = 1.2        # kg/m3
        cp  = 1006.0     # J/kg-K

        dt = float(self.rec_duration)  # seconds (your notebook uses dt=300)

        # Convert L/s -> m3/s
        Vdot = sf_volflow * 1e-3

        # Raw solar power into zone (W) before lag filter
        Qsolar = alpha_solar * GHI  # (m2-equivalent * W/m2 = W)

        for i in range(1, n):
            # Solar lag
            Qsol_eff[i] = Qsol_eff[i-1] + (dt / tau_sol) * (Qsolar[i-1] - Qsol_eff[i-1])

            # Vent computed from model Ti (supply ~ outdoor)
            Qvent = rho * cp * Vdot[i-1] * (Ta[i-1] - Ti[i-1])

            # Separated gains (explicit)
            Q_hvac  = Qhc[i-1]
            Q_solar = Qsol_eff[i-1]
            Q_equip = Qequip[i-1]
            Q_occ   = Qocc[i-1]

            dTi = (
                (Te[i-1] - Ti[i-1]) / (Rie * Ci)
                + (Q_hvac + Q_solar + Q_equip + Q_occ + Qvent) / Ci
            ) * dt

            dTe = (
                (Ti[i-1] - Te[i-1]) / (Rie * Ce)
                + (Ta[i-1] - Te[i-1]) / (Rea * Ce)
            ) * dt

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe

        return DarkGreyModelResult(Ti, X, params, {"Ti": Ti, "Te": Te, "Qsol_eff": Qsol_eff})

# === 3-zone extension: central Ti–Te with lateral coupling to neighbor apartments ===
class TiTeRwQdistQhc(DarkGreyModel):
    """Central zone Ti–Te model with symmetric neighbor-wall coupling.

    States:
      - Ti: central zone indoor air temperature [°C]
      - Te: central zone effective envelope / thermal mass temperature [°C]

    Exogenous inputs (time series in X):
      - Ta: outdoor air temperature [°C]
      - TiL: left neighbor indoor air temperature [°C]
      - TiR: right neighbor indoor air temperature [°C]
      - Qhc: signed HVAC sensible heat to zone [W] (+heating, -cooling)
      - Qsolar, Qequip, Qocc, Qvent: disturbance gains to central zone [W]

    Parameters:
      - Ci, Ce [J/K] (effective capacitances)
      - Rie, Rea [K/W] (central zone internal and ambient resistances)
      - Rw [K/W] (effective resistance to each neighbor; assumed symmetric)
      - beta_hc [-] (HVAC effectiveness scaling)
      - Ti0, Te0 [°C] (initial conditions; Te0 is stabilized to Ti0 by default)

    Notes:
      - Neighbor zones are NOT modeled as states; TiL and TiR are boundary conditions.
      - Heat flow to neighbors can be computed post-fit:
          Qw_left  = (Ti - TiL)/Rw
          Qw_right = (Ti - TiR)/Rw
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ic_param_names = ["Ti0", "Te0"]
        self.rc_param_names = ["Ci", "Ce", "Rie", "Rea", "Rw"]
        self.input_param_names = ["Ta", "TiL", "TiR", "Qhc", "Qsolar", "Qequip", "Qocc", "Qvent"]
        self.extra_param_names = ["beta_hc"]

    def model(self, params, X):
        num_rec = len(X["Ta"])

        Ti = np.zeros(num_rec)
        Te = np.zeros(num_rec)

        Ti[0] = float(params["Ti0"].value)
        # Stabilize Te startup to avoid unphysical initial transients.
        Te[0] = float(params["Ti0"].value)

        Rie = float(params["Rie"].value)
        Rea = float(params["Rea"].value)
        Rw  = float(params["Rw"].value)
        Ci  = float(params["Ci"].value)
        Ce  = float(params["Ce"].value)

        beta_hc = float(params["beta_hc"].value)

        Ta     = X["Ta"]
        TiL    = X["TiL"]
        TiR    = X["TiR"]
        Qhc    = X["Qhc"]
        Qsolar = X["Qsolar"]
        Qequip = X["Qequip"]
        Qocc   = X["Qocc"]
        Qvent  = X["Qvent"]

        for i in range(1, num_rec):
            # Central-zone disturbances
            Qint  = Qequip[i-1] + Qocc[i-1]
            Qdist = Qsolar[i-1] + Qvent[i-1] + Qint

            # Lateral conductive exchange with neighbors (positive adds heat to central)
            Qw = (TiL[i-1] - Ti[i-1]) / Rw + (TiR[i-1] - Ti[i-1]) / Rw

            dTi = (
                (Te[i-1] - Ti[i-1]) / (Rie * Ci)
                + (Qdist + beta_hc * Qhc[i-1] + Qw) / Ci
            ) * self.rec_duration

            dTe = (
                (Ti[i-1] - Te[i-1]) / (Rie * Ce)
                + (Ta[i-1] - Te[i-1]) / (Rea * Ce)
            ) * self.rec_duration

            Ti[i] = Ti[i-1] + dTi
            Te[i] = Te[i-1] + dTe

        # Include neighbor-wall heat flows as outputs for convenience
        Qw_left  = (Ti - TiL) / Rw   # W, + means heat leaving central to left
        Qw_right = (Ti - TiR) / Rw   # W, + means heat leaving central to right

        return DarkGreyModelResult(
            Ti,
            X,
            params,
            {"Ti": Ti, "Te": Te, "Qw_left": Qw_left, "Qw_right": Qw_right},
        )
    


    """
    3-zone model (central zone output; neighbors are measured boundary temps).

    Output (Z):
      - Ti1 (central indoor air temperature)

    States (var):
      - Te, Tw_left, Tw_right, Qw_left, Qw_right

    REQUIRED X COLUMN ORDER (do not change):
      0: Ta      [°C]
      1: Ti2     [°C]  left neighbor temp
      2: Ti3     [°C]  right neighbor temp
      3: Qhc     [W]   signed HVAC heat to zone (+ heating, - cooling)
      4: Qsolar  [W]
      5: Qequip  [W]
      6: Qocc    [W]
      7: Qvent   [W]

    Internally:
      Qint  = Qequip + Qocc
      Qdist = Qsolar + Qvent + Qint
      Qin   = Qdist + beta_hc * Qhc
    """

    def __init__(self, params, rec_duration=1.0):
        super().__init__(params=params, rec_duration=rec_duration)

        

    def model(self, params, X):
        dt = self.rec_duration

                # --- Robust X parsing (supports DataFrame, dict, ndarray, boxed objects) ---
        X_in = X
        X = np.asarray(X)

        # unbox 0-d object arrays (common during optimizer callbacks)
        if X.shape == ():
            X = X.item()

        def _as_1d(a):
            a = np.asarray(a)
            if a.shape == ():  # scalar
                a = np.repeat(float(a), n)
            return a.astype(float).ravel()

        # Preferred: column-name access (matches your last working notebook)
        if hasattr(X, "columns") or isinstance(X, dict):
            # If it's a DataFrame-like, keep it; if it's a dict, use dict access
            Xobj = X

            # Determine length n from any available column
            if hasattr(Xobj, "columns"):
                n = len(Xobj)
                get = lambda k: Xobj[k].to_numpy()
            else:
                # dict case: values may be arrays or scalars
                # infer n from first array-like value
                first_val = next(iter(Xobj.values()))
                n = len(np.asarray(first_val)) if np.asarray(first_val).ndim > 0 else 1
                get = lambda k: Xobj[k]

            Ta     = _as_1d(get("Ta"))
            TiL    = _as_1d(get("TiL"))   # note: notebook renames Ti2->TiL
            TiR    = _as_1d(get("TiR"))   # note: notebook renames Ti3->TiR
            Qhc    = _as_1d(get("Qhc"))
            Qsolar = _as_1d(get("Qsolar"))
            Qequip = _as_1d(get("Qequip"))
            Qocc   = _as_1d(get("Qocc"))
            Qvent  = _as_1d(get("Qvent"))

        else:
            # Fallback: numeric matrix with fixed column order (n, 8)
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:
                X = np.atleast_2d(X)
            if X.ndim != 2 or X.shape[1] < 8:
                raise ValueError(f"Expected X as (n,8)+ numeric array, got shape {X.shape}")

            n = X.shape[0]
            Ta     = X[:, 0]
            TiL    = X[:, 1]
            TiR    = X[:, 2]
            Qhc    = X[:, 3]
            Qsolar = X[:, 4]
            Qequip = X[:, 5]
            Qocc   = X[:, 6]
            Qvent  = X[:, 7]

        Qint  = Qequip + Qocc
        Qdist = Qsolar + Qvent + Qint

        n = X.shape[0]

        # States
        Ti  = np.zeros(n)
        Te  = np.zeros(n)
        TwL = np.zeros(n)
        TwR = np.zeros(n)

        # Initial conditions
        Ti[0]  = params["Ti0"].value
        Te[0]  = params["Te0"].value
        TwL[0] = params["TwL0"].value
        TwR[0] = params["TwR0"].value

        # Parameters
        Ci = params["Ci"].value
        Ce = params["Ce"].value
        Cw = params["Cw"].value

        Rie = params["Rie"].value
        Rea = params["Rea"].value
        Rw  = params["Rw"].value

        beta_hc = params["beta_hc"].value

        # Diagnostics (heat flow from central into each shared wall)
        Qw_left  = np.zeros(n)
        Qw_right = np.zeros(n)

        for k in range(1, n):
            Qin = Qdist[k-1] + beta_hc * Qhc[k-1]

            # Central zone balance (positive into Ti)
            q_ie = (Te[k-1]  - Ti[k-1]) / Rie
            q_wL = (TwL[k-1] - Ti[k-1]) / Rw
            q_wR = (TwR[k-1] - Ti[k-1]) / Rw

            dTi = (q_ie + q_wL + q_wR + Qin) / Ci
            Ti[k] = Ti[k-1] + dt * dTi

            # Envelope node balance (positive into Te)
            q_ti = (Ti[k-1] - Te[k-1]) / Rie
            q_ea = (Ta[k-1] - Te[k-1]) / Rea

            dTe = (q_ti + q_ea) / Ce
            Te[k] = Te[k-1] + dt * dTe

            # Shared-wall nodes: Ti <-> Tw <-> Tneighbor with two equal resistances Rw
            dTwL = ((Ti[k-1] - TwL[k-1]) / Rw + (TiL[k-1] - TwL[k-1]) / Rw) / Cw
            dTwR = ((Ti[k-1] - TwR[k-1]) / Rw + (TiR[k-1] - TwR[k-1]) / Rw) / Cw
            TwL[k] = TwL[k-1] + dt * dTwL
            TwR[k] = TwR[k-1] + dt * dTwR

            # Heat flow (central -> wall), W
            Qw_left[k]  = (Ti[k-1] - TwL[k-1]) / Rw
            Qw_right[k] = (Ti[k-1] - TwR[k-1]) / Rw

        return DarkGreyModelResult(
            Z=Ti,
            X=X,
            params=params,
            var={
                "Te": Te,
                "Tw_left": TwL,
                "Tw_right": TwR,
                "Qw_left": Qw_left,
                "Qw_right": Qw_right,
            },
        )


class TiTeRwCwQdistQhc(DarkGreyModel):
    """
    3-zone grey-box model (central zone output; neighbors are measured boundary temps).

    Output (Z):
      - Ti (central indoor air temperature)

    States (var):
      - Te, Tw_left, Tw_right, Qw_left, Qw_right

    Expected inputs (preferred column names):
      - Ta      [°C]  outdoor air temp
      - TiL     [°C]  left neighbor indoor air temp
      - TiR     [°C]  right neighbor indoor air temp
      - Qhc     [W]   signed HVAC heat to zone (+ heating, - cooling)
      - Qsolar  [W]
      - Qequip  [W]
      - Qocc    [W]
      - Qvent   [W]

    Backwards-compatible aliases:
      - Ti2 -> TiL
      - Ti3 -> TiR

    Internally:
      Qint  = Qequip + Qocc
      Qdist = Qsolar + Qvent + Qint
      Qin   = Qdist + beta_hc * Qhc
    """

    def __init__(self, params, rec_duration=1.0):
        super().__init__(params=params, rec_duration=rec_duration)

    def model(self, params, X):
        dt = float(self.rec_duration)

        # --------- Normalize X into a DataFrame (robust across DataFrame / dict / ndarray) ----------
        if isinstance(X, pd.DataFrame):
            Xdf = X.copy()
        elif isinstance(X, dict):
            Xdf = pd.DataFrame(X)
        else:
            Xarr = np.asarray(X)

            # Unbox weird optimizer wrappers (0-d object arrays)
            if Xarr.ndim == 0:
                try:
                    Xarr = np.asarray(Xarr.item())
                except Exception as e:
                    raise ValueError(f"Could not unbox X (got scalar/object): {type(X)}") from e

            if Xarr.ndim == 1:
                Xarr = np.atleast_2d(Xarr)

            if Xarr.ndim != 2 or Xarr.shape[1] < 8:
                raise ValueError(f"Expected X as (n, >=8) array-like, got shape {Xarr.shape}")

            Xdf = pd.DataFrame(
                Xarr[:, :8],
                columns=["Ta", "TiL", "TiR", "Qhc", "Qsolar", "Qequip", "Qocc", "Qvent"],
            )

        # Aliases so older CSVs still work
        if "TiL" not in Xdf.columns and "Ti2" in Xdf.columns:
            Xdf["TiL"] = Xdf["Ti2"]
        if "TiR" not in Xdf.columns and "Ti3" in Xdf.columns:
            Xdf["TiR"] = Xdf["Ti3"]

        required = ["Ta", "TiL", "TiR", "Qhc", "Qsolar", "Qequip", "Qocc", "Qvent"]
        missing = [c for c in required if c not in Xdf.columns]
        if missing:
            raise KeyError(f"Missing required X columns: {missing}")

        n = len(Xdf)

        # Inputs as numpy arrays
        Ta     = Xdf["Ta"].to_numpy(dtype=float)
        TiL    = Xdf["TiL"].to_numpy(dtype=float)
        TiR    = Xdf["TiR"].to_numpy(dtype=float)
        Qhc    = Xdf["Qhc"].to_numpy(dtype=float)
        Qsolar = Xdf["Qsolar"].to_numpy(dtype=float)
        Qequip = Xdf["Qequip"].to_numpy(dtype=float)
        Qocc   = Xdf["Qocc"].to_numpy(dtype=float)
        Qvent  = Xdf["Qvent"].to_numpy(dtype=float)

        Qint  = Qequip + Qocc
        Qdist = Qsolar + Qvent + Qint

        # States
        Ti  = np.zeros(n, dtype=float)
        Te  = np.zeros(n, dtype=float)
        TwL = np.zeros(n, dtype=float)
        TwR = np.zeros(n, dtype=float)

        # Diagnostics: heat flow (central -> shared wall), W
        Qw_left  = np.zeros(n, dtype=float)
        Qw_right = np.zeros(n, dtype=float)

        # Initial conditions (must exist in params)
        Ti[0]  = float(params["Ti0"].value)
        Te[0]  = float(params["Te0"].value)
        TwL[0] = float(params["TwL0"].value)
        TwR[0] = float(params["TwR0"].value)

        # Parameters
        Ci = float(params["Ci"].value)
        Ce = float(params["Ce"].value)
        Cw = float(params["Cw"].value)

        Rie = float(params["Rie"].value)
        Rea = float(params["Rea"].value)
        Rw  = float(params["Rw"].value)

        beta_hc = float(params["beta_hc"].value)

        # --------- Penalty fallback (NEVER return NaNs to lmfit) ----------
        def penalty_result():
            Ti_bad  = np.full(n, 1e6, dtype=float)
            Te_bad  = np.full(n, 1e6, dtype=float)
            TwL_bad = np.full(n, 1e6, dtype=float)
            TwR_bad = np.full(n, 1e6, dtype=float)
            QwL_bad = np.zeros(n, dtype=float)
            QwR_bad = np.zeros(n, dtype=float)
            return DarkGreyModelResult(
                Z=Ti_bad,
                X=Xdf,
                params=params,
                var={
                    "Te": Te_bad,
                    "Tw_left": TwL_bad,
                    "Tw_right": TwR_bad,
                    "Qw_left": QwL_bad,
                    "Qw_right": QwR_bad,
                },
            )

        # --------- Forward simulation ----------
        for k in range(1, n):
            # Total heat input to central zone
            Qin = Qdist[k - 1] + beta_hc * Qhc[k - 1]

            # Central zone heat balance (positive into Ti)
            q_ie = (Te[k - 1]  - Ti[k - 1]) / Rie
            q_wL = (TwL[k - 1] - Ti[k - 1]) / Rw
            q_wR = (TwR[k - 1] - Ti[k - 1]) / Rw

            dTi = (q_ie + q_wL + q_wR + Qin) / Ci
            Ti[k] = Ti[k - 1] + dt * dTi

            # Envelope node (positive into Te)
            q_ti = (Ti[k - 1] - Te[k - 1]) / Rie
            q_ea = (Ta[k - 1] - Te[k - 1]) / Rea

            dTe = (q_ti + q_ea) / Ce
            Te[k] = Te[k - 1] + dt * dTe

            # Shared-wall nodes: Ti <-> Tw <-> Tneighbor with equal resistances Rw
            dTwL = ((Ti[k - 1] - TwL[k - 1]) / Rw + (TiL[k - 1] - TwL[k - 1]) / Rw) / Cw
            dTwR = ((Ti[k - 1] - TwR[k - 1]) / Rw + (TiR[k - 1] - TwR[k - 1]) / Rw) / Cw

            TwL[k] = TwL[k - 1] + dt * dTwL
            TwR[k] = TwR[k - 1] + dt * dTwR

            # Heat flow (central -> wall), W
            Qw_left[k]  = (Ti[k - 1] - TwL[k - 1]) / Rw
            Qw_right[k] = (Ti[k - 1] - TwR[k - 1]) / Rw

            # Stop NaN/Inf from ever reaching lmfit
            if not (np.isfinite(Ti[k]) and np.isfinite(Te[k]) and np.isfinite(TwL[k]) and np.isfinite(TwR[k])):
                return penalty_result()

        return DarkGreyModelResult(
            Z=Ti,
            X=Xdf,
            params=params,
            var={
                "Te": Te,
                "Tw_left": TwL,
                "Tw_right": TwR,
                "Qw_left": Qw_left,
                "Qw_right": Qw_right,
            },
        )


class TiTeRwCwQdistQhcNew(DarkGreyModel):
    """
    3-zone grey-box model (central zone output; neighbors are measured boundary temps).
    
    Includes 'sub-stepping' to prevent numerical instability when Rw is small.
    Includes 'alpha_solar' scaling factor for solar gains.

    Output (Z):
      - Ti (central indoor air temperature)

    States (var):
      - Te, Tw_left, Tw_right, Qw_left, Qw_right
    """

    def __init__(self, params, rec_duration=1.0):
        super().__init__(params=params, rec_duration=rec_duration)

    def model(self, params, X):
        dt = float(self.rec_duration)
        
        # --- 1. Robust X Parsing (Copy-pasted from your version) ---
        if isinstance(X, pd.DataFrame):
            Xdf = X.copy()
        elif isinstance(X, dict):
            Xdf = pd.DataFrame(X)
        else:
            Xarr = np.asarray(X)
            if Xarr.ndim == 0:
                try:
                    Xarr = np.asarray(Xarr.item())
                except Exception as e:
                    raise ValueError(f"Could not unbox X (got scalar/object): {type(X)}") from e

            if Xarr.ndim == 1:
                Xarr = np.atleast_2d(Xarr)

            if Xarr.ndim != 2 or Xarr.shape[1] < 8:
                raise ValueError(f"Expected X as (n, >=8) array-like, got shape {Xarr.shape}")

            Xdf = pd.DataFrame(
                Xarr[:, :8],
                columns=["Ta", "TiL", "TiR", "Qhc", "Qsolar", "Qequip", "Qocc", "Qvent"],
            )

        # Aliases
        if "TiL" not in Xdf.columns and "Ti2" in Xdf.columns:
            Xdf["TiL"] = Xdf["Ti2"]
        if "TiR" not in Xdf.columns and "Ti3" in Xdf.columns:
            Xdf["TiR"] = Xdf["Ti3"]

        required = ["Ta", "TiL", "TiR", "Qhc", "Qsolar", "Qequip", "Qocc", "Qvent"]
        missing = [c for c in required if c not in Xdf.columns]
        if missing:
            raise KeyError(f"Missing required X columns: {missing}")

        n = len(Xdf)

        # Inputs as numpy arrays
        Ta     = Xdf["Ta"].to_numpy(dtype=float)
        TiL    = Xdf["TiL"].to_numpy(dtype=float)
        TiR    = Xdf["TiR"].to_numpy(dtype=float)
        Qhc    = Xdf["Qhc"].to_numpy(dtype=float)
        Qsolar = Xdf["Qsolar"].to_numpy(dtype=float)
        Qequip = Xdf["Qequip"].to_numpy(dtype=float)
        Qocc   = Xdf["Qocc"].to_numpy(dtype=float)
        Qvent  = Xdf["Qvent"].to_numpy(dtype=float)

        # --- 2. Parameters ---
        # Initial conditions
        Ti  = np.zeros(n, dtype=float)
        Te  = np.zeros(n, dtype=float)
        TwL = np.zeros(n, dtype=float)
        TwR = np.zeros(n, dtype=float)
        
        Ti[0]  = float(params["Ti0"].value)
        Te[0]  = float(params["Te0"].value)
        TwL[0] = float(params["TwL0"].value)
        TwR[0] = float(params["TwR0"].value)

        # RC Parameters
        Ci = float(params["Ci"].value)
        Ce = float(params["Ce"].value)
        Cw = float(params["Cw"].value)
        Rie = float(params["Rie"].value)
        Rea = float(params["Rea"].value)
        Rw  = float(params["Rw"].value)
        beta_hc = float(params["beta_hc"].value)

        # NEW: Alpha Solar (defaults to 1.0 if you didn't add it to notebook)
        alpha_solar = 1.0
        if "alpha_solar" in params:
            alpha_solar = float(params["alpha_solar"].value)

        # Diagnostics
        Qw_left  = np.zeros(n, dtype=float)
        Qw_right = np.zeros(n, dtype=float)
        
        # --- 3. Safety Sub-stepping Setup ---
        # We split the main time step (e.g. 300s) into smaller chunks (e.g. 10 x 30s)
        # This keeps the math stable even if Rw is very small.
        sub_steps = 10 
        dt_sub = dt / sub_steps

        # --- 4. Simulation Loop ---
        for k in range(1, n):
            # Previous state (starting point for this step)
            ti_curr = Ti[k-1]
            te_curr = Te[k-1]
            twl_curr = TwL[k-1]
            twr_curr = TwR[k-1]
            
            # Constant inputs for this record
            # Notice alpha_solar is applied here
            Qint  = Qequip[k-1] + Qocc[k-1]
            Qdist = (Qsolar[k-1] * alpha_solar) + Qvent[k-1] + Qint
            Qin_k   = Qdist + beta_hc * Qhc[k-1]
            
            ta_k  = Ta[k-1]
            til_k = TiL[k-1]
            tir_k = TiR[k-1]

            # Run sub-steps
            for _ in range(sub_steps):
                # Derivatives based on current micro-step state
                # Central Zone
                q_ie = (te_curr  - ti_curr) / Rie
                q_wL = (twl_curr - ti_curr) / Rw
                q_wR = (twr_curr - ti_curr) / Rw
                dTi = (q_ie + q_wL + q_wR + Qin_k) / Ci
                
                # Envelope
                q_ti = (ti_curr - te_curr) / Rie
                q_ea = (ta_k    - te_curr) / Rea
                dTe = (q_ti + q_ea) / Ce
                
                # Shared Walls
                dTwL = ((ti_curr - twl_curr)/Rw + (til_k - twl_curr)/Rw) / Cw
                dTwR = ((ti_curr - twr_curr)/Rw + (tir_k - twr_curr)/Rw) / Cw
                
                # Update
                ti_curr  += dTi * dt_sub
                te_curr  += dTe * dt_sub
                twl_curr += dTwL * dt_sub
                twr_curr += dTwR * dt_sub

            # Store final result for this record
            Ti[k]  = ti_curr
            Te[k]  = te_curr
            TwL[k] = twl_curr
            TwR[k] = twr_curr

            # Diagnostics (Heat flow at start of step, matching old logic)
            Qw_left[k]  = (Ti[k - 1] - TwL[k - 1]) / Rw
            Qw_right[k] = (Ti[k - 1] - TwR[k - 1]) / Rw

            # Fail-fast check (optional, but good for debugging)
            if not (np.isfinite(ti_curr) and np.isfinite(te_curr)):
                 return self._penalty_result(n, Xdf, params)

        return DarkGreyModelResult(
            Z=Ti,
            X=Xdf,
            params=params,
            var={
                "Te": Te,
                "Tw_left": TwL,
                "Tw_right": TwR,
                "Qw_left": Qw_left,
                "Qw_right": Qw_right,
            },
        )

    def _penalty_result(self, n, Xdf, params):
        """Helper to return a 'bad' result instead of crashing."""
        big_val = 1e6
        return DarkGreyModelResult(
            Z=np.full(n, big_val),
            X=Xdf,
            params=params,
            var={
                "Te": np.full(n, big_val),
                "Tw_left": np.full(n, big_val),
                "Tw_right": np.full(n, big_val),
                "Qw_left": np.zeros(n),
                "Qw_right": np.zeros(n),
            },
        )


class TiTeRwCwQdistQhc_IDA_Baseline(DarkGreyModel):
    """
    IDA-solar baseline for central zone.

    Structure (aligned with best representative run):
      - WALL = 2R1C (two resistances, one capacitance)
      - VENT = split (separate ventilation influence parameterization)
      - SOL  = lag (first-order solar effective gain state)
      - SM   = 15 min smoothing assumed upstream (data step)

    Output:
      Ti (central indoor air temperature)

    States:
      Ti   indoor air temp
      Te   envelope / effective node
      Qsol_eff  effective solar gain after first-order lag

    Inputs (expected column names):
      Ta         [°C] outdoor air temperature
      TiL        [°C] left neighbor indoor temperature (boundary)
      TiR        [°C] right neighbor indoor temperature (boundary)
      Qhc        [W]  signed HVAC heat to zone (+heat, -cool)
      Qsolar_IDA [W]  solar heat gain signal from IDA (already in W)
      VdotL      [m3/s] (optional) left ventilation flow component
      VdotR      [m3/s] (optional) right ventilation flow component
      VdotC      [m3/s] (optional) central ventilation flow component
      Vdot       [m3/s] (fallback) total/central ventilation flow

    Notes:
      - The “VENT=split” behavior here is implemented as a single beta_vent scaling applied
        to a computed ventilation load using whatever Vdot signal is available.
      - Neighbor coupling is represented via Rwi/Rwo pathways into Te (effective envelope node).
      - b_T is included as a small temperature-dependent bias term (often absorbs sensor/physics mismatch).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Initial conditions
        self.ic_param_names = ["Ti0", "Te0", "Qsol0"]

        # Core RC params (air/envelope)
        self.rc_param_names = ["Ci", "Ce", "Rie", "Rea"]

        # Wall/coupling params (2R1C wall-ish effective)
        self.extra_param_names = ["Rwi", "Rwo", "Cw"]

        # Gain scalars / bias / ventilation scaling / solar lag
        self.gain_param_names = ["beta_hvac", "beta_vent", "b_T", "tau_solar_h"]

        # Inputs (match your CSV)
        self.input_param_names = ["Ta", "TiL", "TiR", "Qhc", "Qsolar_IDA"]

        # Optional vent signals (your training code can pass these if present)
        self.optional_inputs = ["Vdot", "VdotC", "VdotL", "VdotR"]

    def _get(self, u, name, default=None):
        return u[name] if name in u.dtype.names else default

    def model(self, params, u, dt):
        """
        params: dict-like of parameter values
        u: structured array row or dict-like with inputs
        dt: timestep in seconds
        """
        # --- Unpack parameters ---
        Ci = params["Ci"]
        Ce = params["Ce"]
        Rie = params["Rie"]
        Rea = params["Rea"]

        Rwi = params["Rwi"]
        Rwo = params["Rwo"]
        Cw  = params["Cw"]

        beta_hvac = params["beta_hvac"]
        beta_vent = params["beta_vent"]
        b_T       = params["b_T"]
        tau_solar_h = params["tau_solar_h"]

        # --- Inputs ---
        Ta  = u["Ta"]
        TiL = u["TiL"]
        TiR = u["TiR"]
        Qhc = u["Qhc"]
        Qsolar = u["Qsolar_IDA"]

        # --- Optional ventilation ---
        # Prefer a central flow if present; else fallback to Vdot.
        Vdot = None
        if hasattr(u, "dtype") and u.dtype.names:
            if "VdotC" in u.dtype.names:
                Vdot = u["VdotC"]
            elif "Vdot" in u.dtype.names:
                Vdot = u["Vdot"]
        # If no Vdot provided, default to 0 (model won’t inject vent load)
        if Vdot is None:
            Vdot = 0.0

        # Constants
        rho = 1.2      # kg/m3
        cp  = 1006.0   # J/kg-K

        # Convert tau from hours to seconds; clamp to avoid divide-by-zero.
        tau_sol = max(float(tau_solar_h) * 3600.0, 1e-6)

        # --- State vector expected by DarkGreyModel ---
        # This assumes DarkGreyModel passes/maintains state order consistent with ic_param_names:
        # [Ti, Te, Qsol_eff]
        Ti = self.x[0]
        Te = self.x[1]
        Qsol_eff = self.x[2]

        # --- Solar lag (first-order) ---
        # dQsol_eff/dt = (Qsolar - Qsol_eff) / tau
        Qsol_eff_next = Qsol_eff + (dt / tau_sol) * (Qsolar - Qsol_eff)

        # --- Ventilation heat flow (supply approx outdoor) ---
        # Qvent = rho*cp*Vdot*(Ta - Ti)
        Qvent = rho * cp * Vdot * (Ta - Ti)
        Qvent *= beta_vent

        # --- HVAC scaled ---
        Qhvac = beta_hvac * Qhc

        # --- Bias term: proportional to (Ta - Ti) (or just Ti) ---
        # Here: temperature-dependent correction using (Ta - Ti) as a stable regressor.
        Qbias = b_T * (Ta - Ti)

        # --- Effective wall node (2R1C-ish) ---
        # We treat Te as an envelope node coupled to indoor, outdoor, and neighbors via Rwi/Rwo.
        # Neighbor temps can act as boundary temps to represent adjacent zones.
        #
        # Ti <-> Te via Rie
        # Te <-> Ta via Rea
        # Te <-> TiL via Rwi
        # Te <-> TiR via Rwo
        #
        dTe = (
            (Ti  - Te) / (Rie * Ce)
            + (Ta  - Te) / (Rea * Ce)
            + (TiL - Te) / (Rwi * Ce)
            + (TiR - Te) / (Rwo * Ce)
        ) * dt

        # --- Indoor node ---
        dTi = (
            (Te - Ti) / (Rie * Ci)
            + (Qhvac + Qsol_eff_next + Qvent + Qbias) / Ci
        ) * dt

        Ti_next = Ti + dTi
        Te_next = Te + dTe

        # Update internal state
        self.x = np.array([Ti_next, Te_next, Qsol_eff_next], dtype=float)

        # Output
        return Ti_next


def _dg_input_array(X, key, default=None):
    if isinstance(X, pd.DataFrame):
        if key in X.columns:
            return X[key].to_numpy(dtype=float)
        if default is not None:
            return np.asarray(default, dtype=float)
        raise KeyError(f"Missing required input column '{key}'")
    if isinstance(X, dict):
        if key in X:
            return np.asarray(X[key], dtype=float)
        if default is not None:
            return np.asarray(default, dtype=float)
        raise KeyError(f"Missing required input key '{key}'")
    raise TypeError("X must be a pandas DataFrame or dict-like mapping")


class ThreeZoneStrictQsolarIDA:
    """
    Curated shared-wall RC baseline using IDA-exported zone solar gain.

    This is the representative family-3 simulator used by the curated notebook
    `shared_wall_strict_qsolar_ida_baseline_365days.ipynb`.
    """

    def __init__(self, dt_s=300.0, zone_vol_m3=270.0, ach_infil=0.05):
        self.dt_s = float(dt_s)
        self.zone_vol_m3 = float(zone_vol_m3)
        self.ach_infil = float(ach_infil)
        self.rho = 1.2
        self.cp = 1006.0
        self.bailout_qvent_w = 5e5

    def simulate(self, params, X):
        dt = self.dt_s
        n = len(X)

        Ci = float(params["Ci"])
        Ce = float(params["Ce"])
        Cw = float(params["Cw"])
        Rie = float(params["Rie"])
        Rea = float(params["Rea"])
        Riw = float(params["Riw"])
        Rwo = float(params["Rwo"])
        beta_solar = float(params.get("beta_solar", 1.0))
        tau_solar_h = float(params.get("tau_solar_h", 2.0))
        tau_solar_s = max(1.0, tau_solar_h * 3600.0)
        gamma_oa = float(params.get("gamma_oa", 1.0))
        gamma_infil = float(params.get("gamma_infil", 1.0))
        b_T = float(params.get("b_T", 0.0))

        Ta = _dg_input_array(X, "Ta")
        TiL = _dg_input_array(X, "TiL")
        TiR = _dg_input_array(X, "TiR")
        Qhc = _dg_input_array(X, "Qhc")
        Qequip = _dg_input_array(X, "Qequip")
        Qocc = _dg_input_array(X, "Qocc")
        Qsolar = _dg_input_array(X, "Qsolar_IDA")
        Ti_meas = _dg_input_array(X, "Ti_meas", default=_dg_input_array(X, "Ti", default=np.full(n, Ta[0])))
        sf_c_lps = _dg_input_array(X, "sf_volflow_central")
        sf_c = sf_c_lps / 1000.0

        Vdot_infil = self.ach_infil * self.zone_vol_m3 / 3600.0
        Vdot = gamma_oa * sf_c + gamma_infil * Vdot_infil

        Ti = np.empty(n, float)
        Te = np.empty(n, float)
        TwL = np.empty(n, float)
        TwR = np.empty(n, float)
        Ti[0] = float(params.get("Ti0", Ti_meas[0]))
        Te[0] = 10.0
        TwL[0] = float(params.get("TwL0", Ti_meas[0]))
        TwR[0] = float(params.get("TwR0", Ti_meas[0]))

        Qsol_eff = np.empty(n, float)
        Qsol_eff[0] = 0.0
        Qwall_L = np.full(n, np.nan, float)
        Qwall_R = np.full(n, np.nan, float)

        for k in range(1, n):
            Qsolar_raw = beta_solar * Qsolar[k - 1]
            Qsol_eff[k] = Qsol_eff[k - 1] + (dt / tau_solar_s) * (Qsolar_raw - Qsol_eff[k - 1])
            qsolar_use = Qsol_eff[k - 1]

            qint = Qequip[k - 1] + Qocc[k - 1]
            qvent = self.rho * self.cp * Vdot[k - 1] * (Ta[k - 1] - Ti[k - 1])
            if (not np.isfinite(qvent)) or (abs(qvent) > self.bailout_qvent_w):
                Ti[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qsol_eff[k:] = np.nan
                break

            Qwall_L[k - 1] = (TwL[k - 1] - Ti[k - 1]) / Riw
            Qwall_R[k - 1] = (TwR[k - 1] - Ti[k - 1]) / Riw

            dTi = (
                (Te[k - 1] - Ti[k - 1]) / (Rie * Ci)
                + (TwL[k - 1] - Ti[k - 1]) / (Riw * Ci)
                + (TwR[k - 1] - Ti[k - 1]) / (Riw * Ci)
                + (Qhc[k - 1] + qint + qsolar_use + qvent) / Ci
            ) * dt
            dTe = (
                (Ti[k - 1] - Te[k - 1]) / (Rie * Ce)
                + (Ta[k - 1] - Te[k - 1]) / (Rea * Ce)
            ) * dt
            dTwL = (
                (Ti[k - 1] - TwL[k - 1]) / (Riw * Cw)
                + (TiL[k - 1] - TwL[k - 1]) / (Rwo * Cw)
            ) * dt
            dTwR = (
                (Ti[k - 1] - TwR[k - 1]) / (Riw * Cw)
                + (TiR[k - 1] - TwR[k - 1]) / (Rwo * Cw)
            ) * dt

            Ti[k] = Ti[k - 1] + dTi
            Te[k] = Te[k - 1] + dTe
            TwL[k] = TwL[k - 1] + dTwL
            TwR[k] = TwR[k - 1] + dTwR

        return {
            "Ti": Ti + float(b_T),
            "Te": Te,
            "Tw_left": TwL,
            "Tw_right": TwR,
            "Qsol_eff": Qsol_eff,
            "Qwall_L_pred": Qwall_L,
            "Qwall_R_pred": Qwall_R,
            "Vdot_m3s": Vdot,
            "Vdot_infil_m3s": np.full(n, Vdot_infil, float),
            "Vdot_oa_m3s": sf_c,
        }


class ThreeZoneStrictGHI:
    """
    Curated shared-wall RC comparator using weather-derived GHI forcing.

    This is the representative family-3 solar-comparison simulator used by the
    curated notebook `shared_wall_strict_ghi_parameter_matched_to_qsolar_365days.ipynb`.
    """

    def __init__(self, dt_s=300.0, zone_vol_m3=270.0, ach_infil=0.05, ghi_area_m2=1.0, ghi_w_factor=1.0):
        self.dt_s = float(dt_s)
        self.zone_vol_m3 = float(zone_vol_m3)
        self.ach_infil = float(ach_infil)
        self.ghi_area_m2 = float(ghi_area_m2)
        self.ghi_w_factor = float(ghi_w_factor)
        self.rho = 1.2
        self.cp = 1006.0
        self.bailout_qvent_w = 5e5

    def simulate(self, params, X):
        dt = self.dt_s
        n = len(X)

        Ci = float(params["Ci"])
        Ce = float(params["Ce"])
        Cw = float(params["Cw"])
        Rie = float(params["Rie"])
        Rea = float(params["Rea"])
        Riw = float(params["Riw"])
        Rwo = float(params["Rwo"])
        alpha_solar = float(params.get("alpha_solar", 1.0))
        beta_solar = float(params.get("beta_solar", 1.0))
        tau_solar_h = float(params.get("tau_solar_h", 2.0))
        tau_solar_s = max(1.0, tau_solar_h * 3600.0)
        gamma_oa = float(params.get("gamma_oa", 1.0))
        gamma_infil = float(params.get("gamma_infil", 1.0))
        b_T = float(params.get("b_T", 0.0))

        Ta = _dg_input_array(X, "Ta")
        TiL = _dg_input_array(X, "TiL")
        TiR = _dg_input_array(X, "TiR")
        Qhc = _dg_input_array(X, "Qhc")
        Qequip = _dg_input_array(X, "Qequip")
        Qocc = _dg_input_array(X, "Qocc")
        GHI = _dg_input_array(X, "GHI") * self.ghi_area_m2 * self.ghi_w_factor
        Ti_meas = _dg_input_array(X, "Ti_meas", default=_dg_input_array(X, "Ti", default=np.full(n, Ta[0])))
        sf_c_lps = _dg_input_array(X, "sf_volflow_central")
        sf_c = sf_c_lps / 1000.0

        Vdot_infil = self.ach_infil * self.zone_vol_m3 / 3600.0
        Vdot = gamma_oa * sf_c + gamma_infil * Vdot_infil
        solar_scale = alpha_solar * beta_solar

        Ti = np.empty(n, float)
        Te = np.empty(n, float)
        TwL = np.empty(n, float)
        TwR = np.empty(n, float)
        Ti[0] = float(params.get("Ti0", Ti_meas[0]))
        Te[0] = float(params.get("Te0", Ti_meas[0]))
        TwL[0] = float(params.get("TwL0", Ti_meas[0]))
        TwR[0] = float(params.get("TwR0", Ti_meas[0]))

        Qsol_eff = np.empty(n, float)
        Qsol_eff[0] = solar_scale * GHI[0]
        Qwall_L = np.full(n, np.nan, float)
        Qwall_R = np.full(n, np.nan, float)

        for k in range(1, n):
            Qsolar_raw = solar_scale * GHI[k - 1]
            Qsol_eff[k] = Qsol_eff[k - 1] + (dt / tau_solar_s) * (Qsolar_raw - Qsol_eff[k - 1])
            qsolar_use = Qsol_eff[k - 1]

            qint = Qequip[k - 1] + Qocc[k - 1]
            qvent = self.rho * self.cp * Vdot[k - 1] * (Ta[k - 1] - Ti[k - 1])
            if (not np.isfinite(qvent)) or (abs(qvent) > self.bailout_qvent_w):
                Ti[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qsol_eff[k:] = np.nan
                break

            Qwall_L[k - 1] = (TwL[k - 1] - Ti[k - 1]) / Riw
            Qwall_R[k - 1] = (TwR[k - 1] - Ti[k - 1]) / Riw

            dTi = (
                (Te[k - 1] - Ti[k - 1]) / (Rie * Ci)
                + (TwL[k - 1] - Ti[k - 1]) / (Riw * Ci)
                + (TwR[k - 1] - Ti[k - 1]) / (Riw * Ci)
                + (Qhc[k - 1] + qint + qsolar_use + qvent) / Ci
            ) * dt
            dTe = (
                (Ti[k - 1] - Te[k - 1]) / (Rie * Ce)
                + (Ta[k - 1] - Te[k - 1]) / (Rea * Ce)
            ) * dt
            dTwL = (
                (Ti[k - 1] - TwL[k - 1]) / (Riw * Cw)
                + (TiL[k - 1] - TwL[k - 1]) / (Rwo * Cw)
            ) * dt
            dTwR = (
                (Ti[k - 1] - TwR[k - 1]) / (Riw * Cw)
                + (TiR[k - 1] - TwR[k - 1]) / (Rwo * Cw)
            ) * dt

            Ti[k] = Ti[k - 1] + dTi
            Te[k] = Te[k - 1] + dTe
            TwL[k] = TwL[k - 1] + dTwL
            TwR[k] = TwR[k - 1] + dTwR

        return {
            "Ti": Ti + float(b_T),
            "Te": Te,
            "Tw_left": TwL,
            "Tw_right": TwR,
            "Qsol_eff": Qsol_eff,
            "Qwall_L_pred": Qwall_L,
            "Qwall_R_pred": Qwall_R,
            "Vdot_m3s": Vdot,
            "Vdot_infil_m3s": np.full(n, Vdot_infil, float),
            "Vdot_oa_m3s": sf_c,
        }


class C_6state_lag:
    """
    Curated representative six-state shared-wall simulator with lagged HVAC and
    split solar/internal gains.

    This class is the public-facing family-4 implementation matching the
    balanced-tradeoff specialization used in the curated six-state notebook.
    It intentionally omits later search-time rescue branches such as embedded
    PI control, sensor lag, or explicit input shifts.
    """

    def __init__(self, dt_s=300.0, zone_vol_m3=270.0, ach_infil=0.05):
        self.dt_s = float(dt_s)
        self.zone_vol_m3 = float(zone_vol_m3)
        self.ach_infil = float(ach_infil)
        self.rho = 1.2
        self.cp = 1006.0
        self.bailout_q_w = 1e6

    def simulate(self, params, X):
        dt = self.dt_s
        n = len(X)

        Ci = float(params["Ci"])
        Cs = float(params["Cs"])
        Cm = float(params["Cm"])
        Ce = float(params["Ce"])
        Cw = float(params["Cw"])
        Rea = float(params["Rea"])
        Res = float(params["Res"])
        Rsi = float(params["Rsi"])
        Rsm = float(params["Rsm"])
        Rmi = float(params["Rmi"])
        Riw = float(params["Riw"])
        Rwo = float(params["Rwo"])
        gamma_oa = float(params.get("gamma_oa", 1.0))
        gamma_infil = float(params.get("gamma_infil", 1.0))
        q0 = float(params.get("q0", 0.0))
        q_bg_air = float(params.get("q_bg_air", 0.0))
        tau_solar_s = max(1.0, float(params.get("tau_solar_h", 2.0)) * 3600.0)
        tau_hvac_s = max(1.0, float(params.get("hvac_lag_h", 0.25)) * 3600.0)
        f_solar_air = float(np.clip(params.get("f_solar_air", 0.5), 0.0, 1.0))
        f_qint_air = float(np.clip(params.get("f_qint_air", 0.5), 0.0, 1.0))

        Ta = _dg_input_array(X, "Ta")
        TiL = _dg_input_array(X, "TiL")
        TiR = _dg_input_array(X, "TiR")
        Qhc = _dg_input_array(X, "Qhc")
        if isinstance(X, pd.DataFrame) and "Qint" in X.columns:
            Qint = _dg_input_array(X, "Qint")
        else:
            Qint = _dg_input_array(X, "Qequip", default=np.zeros(n)) + _dg_input_array(X, "Qocc", default=np.zeros(n))
        if isinstance(X, pd.DataFrame) and "Qsolar" in X.columns:
            Qsolar = _dg_input_array(X, "Qsolar")
        else:
            Qsolar = _dg_input_array(X, "Qsolar_IDA")

        if isinstance(X, pd.DataFrame) and "Voa_m3s" in X.columns:
            Voa = _dg_input_array(X, "Voa_m3s")
        else:
            Voa = _dg_input_array(X, "sf_volflow_central") / 1000.0
        if isinstance(X, pd.DataFrame) and "Vinfil_m3s" in X.columns:
            Vinfil = _dg_input_array(X, "Vinfil_m3s")
        else:
            Vinfil = np.full(n, self.ach_infil * self.zone_vol_m3 / 3600.0, float)

        Ti_meas = _dg_input_array(X, "Ti_meas", default=_dg_input_array(X, "Ti", default=np.full(n, Ta[0])))
        Vdot = gamma_oa * Voa + gamma_infil * Vinfil

        Ti = np.empty(n, float)
        Ts = np.empty(n, float)
        Tm = np.empty(n, float)
        Te = np.empty(n, float)
        TwL = np.empty(n, float)
        TwR = np.empty(n, float)
        Ti[0] = float(params.get("Ti0", Ti_meas[0]))
        Ts[0] = float(params.get("Ts0", Ti_meas[0]))
        Tm[0] = float(params.get("Tm0", Ti_meas[0]))
        Te[0] = float(params.get("Te0", Ta[0]))
        TwL[0] = float(params.get("TwL0", Ti_meas[0]))
        TwR[0] = float(params.get("TwR0", Ti_meas[0]))

        Qvent = np.zeros(n, float)
        Qsol_eff = np.zeros(n, float)
        Qsol_air = np.zeros(n, float)
        Qsol_mass = np.zeros(n, float)
        Qint_air = np.zeros(n, float)
        Qint_mass = np.zeros(n, float)
        Qhc_eff = np.zeros(n, float)
        Qhc_eff[0] = Qhc[0]
        Qwall_L = np.zeros(n, float)
        Qwall_R = np.zeros(n, float)

        for k in range(1, n):
            Qvent[k - 1] = self.rho * self.cp * Vdot[k - 1] * (Ta[k - 1] - Ti[k - 1])
            if (not np.isfinite(Qvent[k - 1])) or abs(Qvent[k - 1]) > self.bailout_q_w:
                Ti[k:] = np.nan
                Ts[k:] = np.nan
                Tm[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qhc_eff[k:] = np.nan
                break

            Qwall_L[k - 1] = (TwL[k - 1] - Ti[k - 1]) / Riw
            Qwall_R[k - 1] = (TwR[k - 1] - Ti[k - 1]) / Riw

            Qsol_eff[k] = Qsol_eff[k - 1] + (dt / tau_solar_s) * (Qsolar[k - 1] - Qsol_eff[k - 1])
            Qhc_eff[k] = Qhc_eff[k - 1] + (dt / tau_hvac_s) * (Qhc[k - 1] - Qhc_eff[k - 1])

            qsol_use = Qsol_eff[k - 1]
            qsol_air = f_solar_air * qsol_use
            qsol_mass = (1.0 - f_solar_air) * qsol_use
            qint_air = f_qint_air * Qint[k - 1]
            qint_mass = (1.0 - f_qint_air) * Qint[k - 1]

            Qsol_air[k - 1] = qsol_air
            Qsol_mass[k - 1] = qsol_mass
            Qint_air[k - 1] = qint_air
            Qint_mass[k - 1] = qint_mass

            dTi = (
                (Ts[k - 1] - Ti[k - 1]) / (Rsi * Ci)
                + (Tm[k - 1] - Ti[k - 1]) / (Rmi * Ci)
                + Qvent[k - 1] / Ci
                + (qint_air + Qhc_eff[k - 1] + q0 + q_bg_air + qsol_air) / Ci
                + Qwall_L[k - 1] / Ci
                + Qwall_R[k - 1] / Ci
            ) * dt
            dTs = (
                (Te[k - 1] - Ts[k - 1]) / (Res * Cs)
                + (Ti[k - 1] - Ts[k - 1]) / (Rsi * Cs)
                + (Tm[k - 1] - Ts[k - 1]) / (Rsm * Cs)
            ) * dt
            dTm = (
                (Ts[k - 1] - Tm[k - 1]) / (Rsm * Cm)
                + (Ti[k - 1] - Tm[k - 1]) / (Rmi * Cm)
                + (qsol_mass + qint_mass) / Cm
            ) * dt
            dTe = (
                (Ta[k - 1] - Te[k - 1]) / (Rea * Ce)
                + (Ts[k - 1] - Te[k - 1]) / (Res * Ce)
            ) * dt
            dTwL = (
                (TiL[k - 1] - TwL[k - 1]) / (Rwo * Cw)
                + (Ti[k - 1] - TwL[k - 1]) / (Riw * Cw)
            ) * dt
            dTwR = (
                (TiR[k - 1] - TwR[k - 1]) / (Rwo * Cw)
                + (Ti[k - 1] - TwR[k - 1]) / (Riw * Cw)
            ) * dt

            Ti[k] = Ti[k - 1] + dTi
            Ts[k] = Ts[k - 1] + dTs
            Tm[k] = Tm[k - 1] + dTm
            Te[k] = Te[k - 1] + dTe
            TwL[k] = TwL[k - 1] + dTwL
            TwR[k] = TwR[k - 1] + dTwR

        return {
            "Ti": Ti,
            "Ts": Ts,
            "Tm": Tm,
            "Te": Te,
            "Tw_left": TwL,
            "Tw_right": TwR,
            "Qvent": Qvent,
            "Qsol_eff": Qsol_eff,
            "Qsol_air": Qsol_air,
            "Qsol_mass": Qsol_mass,
            "Qint_air": Qint_air,
            "Qint_mass": Qint_mass,
            "Qhc_effective": Qhc_eff,
            "Qwall_L_model": Qwall_L,
            "Qwall_R_model": Qwall_R,
            "Vdot_m3s": Vdot,
            "Vdot_oa_m3s": Voa,
            "Vdot_infil_m3s": Vinfil,
        }
