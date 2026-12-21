local Kefalonia_duplex = {}
Kefalonia_duplex.__index = Kefalonia_duplex

-- Constant parameters
Kefalonia_duplex.b = 0.03  -- Assumed base frictional parameter
Kefalonia_duplex.V0 = 1.0e-6  -- Reference slip velocity
Kefalonia_duplex.f0 = 0.6  -- Static friction coefficient
Kefalonia_duplex.Vp = 18e-3/(365*3600*24)  -- Plate loading velocity
Kefalonia_duplex.Vzero = 1e-20  -- Small initial velocity for stability

-- Material properties
Kefalonia_duplex.rho0 = 2.670  -- Density
Kefalonia_duplex.cs = 3.5  -- Shear wave speed in km/s
Kefalonia_duplex.nu = 0.25  -- Poisson's ratio


function Kefalonia_duplex.new(params)
    local self = setmetatable({}, Kefalonia_duplex)
    return self
end


local function cosine_rise(s)
    s = math.max(0.0, math.min(1.0, s))
    return 0.5 * (1.0 - math.cos(math.pi * s))
end

local x_sw, y_sw = -62.421, -84.462
local x_ne, y_ne =  -9.416,  53.041
-- local x_ne, y_ne =  -13.32, 13.30 --for simplified geometry
local dx, dy = x_ne - x_sw, y_ne - y_sw
local length = math.sqrt(dx * dx + dy * dy)
local sx, sy = dx / length, dy / length

-- Along-strike stations of the lateral extension tips in the mesh.
-- The origin and strike above remain tied to the original KTF endpoints.
-- Values are the projected tips from the lateral-extension generator.
local station_sw_tip = -39.520
local station_ne_tip = 187.141

local ktf_dip = math.rad(75.0)
local end_taper_km = 15.0
local bottom_depth_km = 50.0
local bottom_taper_km = 15.0

function Kefalonia_duplex:boundary(x, y, z, t)
    -- Apply equal and opposite strike-parallel motion to the exterior walls.
    -- The lateral fault extensions lie between these two x thresholds.
    if x <= -200 then
        local u = 0.5 * self.Vp * t
        return u * sx, u * sy, 0.0
    end

    if x>= 200 then
        local u = -0.5 * self.Vp * t
        return u * sx, u * sy, 0.0
    end

    -- Tag 5 also covers the lateral extensions and the deep fault patches.
    -- Taper at the new outer tips so loading continues across the old joins.
    local depth = -z
    local x_ref = x - depth / math.tan(ktf_dip)
    local station = (x_ref - x_sw) * sx + (y - y_sw) * sy

    local w_sw = cosine_rise((station - station_sw_tip) / end_taper_km)
    local w_ne = cosine_rise((station_ne_tip - station) / end_taper_km)
    local w_depth = cosine_rise(
        (bottom_depth_km - depth) / bottom_taper_km
    )

    local u = self.Vp * t * w_sw * w_ne * w_depth
    return u * sx, u * sy, 0.0
end


function Kefalonia_duplex:mu(x, y, z)
    return self.cs^2 * self.rho0
end

function Kefalonia_duplex:lam(x, y, z)
    return 2 * self.nu * self:mu(x, y, z) / (1 - 2 * self.nu)
end

function Kefalonia_duplex:eta(x, y, z)
    return self.cs * self.rho0 / 2.0
end

function Kefalonia_duplex:L(x, y, z)
    return 0.14
end

function Kefalonia_duplex:Sinit(x, y, z)
    return 0.0, 0.0
end


local function weakening_weight(z)
    local depth = -z  -- Depth in km, positive downward.

    -- Use the same depth transitions for friction and initial slip rate.
    local shallow = cosine_rise((depth - 2.5) / 5.0)
    local deep = cosine_rise((17.5 - depth) / 5.0)
    return shallow * deep
end

function Kefalonia_duplex:a(x, y, z)
    local a_weakening = 0.026
    local a_strengthening = 0.034
    return a_strengthening
        + weakening_weight(z) * (a_weakening - a_strengthening)
end


function Kefalonia_duplex:Vinit(x, y, z)
    -- Set the background rate to 5% of Vp in the fully weakening band.
    local locked_fraction = 0.05
    local locked_weight = weakening_weight(z)
    local background = self.Vp
        * (1.0 - (1.0 - locked_fraction) * locked_weight)

    -- Nucleation center and radius in mesh coordinates (km).
    local x0, y0, z0 = -42.18, -42.27, -10.35
    local radius = 2.5
    local dx, dy, dz = x - x0, y - y0, z - z0
    local distance = math.sqrt(dx * dx + dy * dy + dz * dz)

    if distance >= radius then
        return self.Vzero, background
    end

    -- Smoothly blend from the peak rate to the local background rate.
    local weight = 0.5 * (1.0 + math.cos(math.pi * distance / radius))
    local peak_velocity = 0.03  -- m/s
    local velocity = background + weight * (peak_velocity - background)

    return self.Vzero, velocity
end


function Kefalonia_duplex:sn_pre(x, y, z)
    return 50.0  -- Effective normal stress in MPa
end

function Kefalonia_duplex:tau_pre(x, y, z)
    local Vi1, Vi2 = self:Vinit(x, y, z)
    local Vi = math.abs(Vi2)
    local sn = self:sn_pre(x, y, z)
    local ax = self:a(x, y, z)
    local e = math.exp((self.f0 + self.b * math.log(self.V0 / self.Vp)) / ax)
    local tau0 = sn * ax * math.asinh((Vi2 / (2.0 * self.V0)) * e)
                 + self:eta(x, y, z) * Vi2
    return 0, -tau0 * Vi2 / Vi
end

Kefalonia_duplex1 = Kefalonia_duplex.new()
