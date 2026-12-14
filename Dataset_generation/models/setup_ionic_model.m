function model = setup_ionic_model(cfg)
%SETUP_IONIC_MODEL ORd11 parameters, initial state and current localization.
%   model = SETUP_IONIC_MODEL(cfg) for cfg.model = "ORd11" (O'Hara et al.,
%   PLoS Comput. Biol. 2011), the only ionic model of the package.  Fields:
%   p (parameters and current indices), x0 (1 x 41 initial voltage and
%   states), Nstate, Ncurrents, ionic_fun (@fun_ORd11), loc_vec (1 x Ncurrents
%   fraction of each current on the ID membrane) and scaleI.  An empty
%   cfg.stim_dur / cfg.stim_amp uses 2 ms / 50 uA/uF.

Aax = 2 * pi * cfg.r * cfg.L;  % Axial membrane area, um^2.
Adisc = pi * cfg.r^2;  % Area of one intercalated disc, um^2.
Atot = Aax + 2 * Adisc;  % Total cell membrane area, um^2.
Ctot = Atot * cfg.Cm;  % Total cell capacitance, uF.

switch lower(cfg.model)
    case "ord11"
        p.iina = 1;
        p.iinal = 2;
        p.iito = 3;
        p.iical = 4;
        p.iikr = 5;
        p.iiks = 6;
        p.iik1 = 7;
        p.iinaca_i = 8;
        p.iinaca_ss = 9;
        p.iinak = 10;
        p.iikb = 11;
        p.iinab = 12;
        p.iicab = 13;
        p.iipca = 14;

        p.fSERCA = 1;
        p.fRyR = 1;
        p.ftauhL = 1;
        p.fCaMKa = 1;
        p.fIleak = 1;
        p.fJrel = 1;

        x0 = Initial_ORd11();
        Ncurrents = 14;
        Nstate = 40;
        ionic_fun = @fun_ORd11;

        loc_vec = zeros(1, Ncurrents);
        loc_vec(p.iina) = cfg.locINa;
        loc_vec(p.iik1) = cfg.locIK1;
        loc_vec(p.iical) = cfg.locICa;
        loc_vec(p.iinak) = cfg.locINaK;
        loc_vec(p.iito) = 2 * Adisc / Atot;
        loc_vec(p.iikr) = 2 * Adisc / Atot;
        loc_vec(p.iiks) = 2 * Adisc / Atot;

        if isempty(cfg.stim_dur)
            p.stim_dur = 2;
        else
            p.stim_dur = cfg.stim_dur;
        end
        if isempty(cfg.stim_amp)
            p.stim_amp = 50;
        else
            p.stim_amp = cfg.stim_amp;
        end

    otherwise
        error("Unknown ionic model: %s", cfg.model);
end

p.L = cfg.L;
p.r = cfg.r;
p.Ctot = Ctot;
p.Na_o = cfg.Na_b;
p.K_o = cfg.K_b;
p.Ca_o = cfg.Ca_b;

model.p = p;
model.x0 = x0(:)';
model.Nstate = Nstate;
model.Ncurrents = Ncurrents;
model.ionic_fun = ionic_fun;
model.loc_vec = loc_vec;
model.scaleI = ones(1, Ncurrents);
end
