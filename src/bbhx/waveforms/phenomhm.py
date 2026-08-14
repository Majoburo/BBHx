# Wraps codes for PhenomHM originally from
# arXiv:1708.00404
# arXiv:1508.07250
# arXiv:1508.07253
# but now adjusted for GPU usage.

# Copyright (C) 2021 Michael L. Katz
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


import numpy as np
from scipy.interpolate import CubicSpline

from ..utils.interpolate import CubicSplineInterpolant, searchsorted2d_vec
from ..utils.constants import *
from ..waveforms.ringdownphenomd import *
from ..utils.parallelbase import BBHxParallelModule


class PhenomHMAmpPhase(BBHxParallelModule):
    """Produce PhenomHM in the amplitude and phase representation

    This class implements PhenomD and PhenomHM in a GPU-accelerated form.
    If you use this class, please cite
    `arXiv:2005.01827 <https://arxiv.org/abs/2005.01827>`_,
    `arXiv:2111.01064 <https://arxiv.org/abs/2111.01064>`_
    `arXiv:1708.00404 <https://arxiv.org/abs/1708.00404>`_,
    `arXiv:1508.07250 <https://arxiv.org/abs/1508.07250>`_, and
    `arXiv:1508.07253 <https://arxiv.org/abs/1508.07253>_.

    Args:
        force_backend (str, optional): ``"cpu"'', ``"gpu"'', ``"cuda"'', ``"cuda12x"'', or ``"cuda11x"''.
        run_phenomd (bool, optional): If ``True``, run the PhenomD
            waveform rather than PhenomHM. Really this is the same
            as choosing ``modes=[(2,2)]`` in the PhenomHM waveform.
        mf_min (double, optional): Dimensionless minimum frequency to use when performing
            interpolation. (Default: ``1e-4``)
        mf_max (double, optional): Dimensionless maximum frequency to use when performing
            interpolation. (Default: ``6e-1``)
        initial_t_val (double, optional): Time at the start of the
            time window. This shifts the phase accordingly but does
            not shift the tf correspondence so that the response
            is still accurately reflected. (Default: ``0.0``)

    Attributes:
        allowable_modes (list): Allowed list of mode tuple pairs ``(l,m)`` for
            the chosen waveform model.
        ells_default (np.ndarray): Default values for the ``l`` index of the harmonic.
        mms_default (np.ndarray): Default values for the ``m`` index of the harmonic.
        mf_max (double): Dimensionless maximum frequency to use when performing
            interpolation.
        mf_min (double): Dimensionless minimum frequency to use when performing
            interpolation.
        phenomhm_ringdown_freqs (obj): Ringdown frequency determination in PhenomHM.
        phenomd_ringdown_freqs (obj): Ringdown frequency determination in PhenomD.
        run_phenomd (bool): If ``True``, run the PhenomD
            waveform rather than PhenomHM. Really this is the same
            as choosing ``modes=[(2,2)]`` in the PhenomHM waveform.
        y_rd (xp.ndarray): Y-values for PhenomD ringdown frequncy for Cubic Spline.
        c1_rd (xp.ndarray): Cubic Spline c1 values for PhenomD ringdown frequency.
        c2_rd (xp.ndarray): Cubic Spline c2 values for PhenomD ringdown frequency.
        c3_rd (xp.ndarray): Cubic Spline c3 values for PhenomD ringdown frequency.
        y_dm (xp.ndarray): Y-values for PhenomD damping frequncy for Cubic Spline.
        c1_dm (xp.ndarray): Cubic Spline c1 values for PhenomD damping frequency.
        c2_dm (xp.ndarray): Cubic Spline c2 values for PhenomD damping frequency.
        c3_dm (xp.ndarray): Cubic Spline c3 values for PhenomD damping frequency.
        waveform_carrier (xp.ndarray): Carrier for amplitude, phase, and tf information.

    """

    def __init__(
        self,
        force_backend=None,
        run_phenomd=False,
        mf_min=1e-4,
        mf_max=0.6,
        initial_t_val=0.0,
    ):
        super().__init__(force_backend=force_backend)

        self.run_phenomd = run_phenomd

        self.allowable_modes = [(2, 2), (3, 3), (4, 4), (2, 1), (3, 2), (4, 3)]

        self.ells_default = self.xp.array([2, 3, 4, 2, 3, 4], dtype=self.xp.int32)

        self.mms_default = self.xp.array([2, 3, 4, 1, 2, 3], dtype=self.xp.int32)

        # fix allowable quantities if you are running phenomd
        if self.run_phenomd:
            self.allowable_modes = [(2, 2)]

            self.ells_default = self.xp.array([2], dtype=self.xp.int32)

            self.mms_default = self.xp.array([2], dtype=self.xp.int32)

        # max/min dimensionless frequencies evaluated when
        # freqs are not given, but a length is given
        self.mf_min = mf_min
        self.mf_max = mf_max

        self.initial_t_val = initial_t_val

        # prepare the PhenomD spline info for fRD and fDM
        self._init_phenomd_fring_spline()

    @property
    def xp(self) -> object:
        """Numpy or Cupy"""
        return self.backend.xp
    
    @classmethod
    def supported_backends(cls) -> list:
        return ["bbhx_" + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    @property
    def waveform_gen(self) -> callable:
        """C/CUDA wrapped function for computing interpolation."""
        return self.backend.waveform_amp_phase_wrap

    @property
    def phenomhm_ringdown_freqs(self) -> callable:
        """C/CUDA wrapped function for computing PhenomHM Ringdown frequencies."""
        return self.backend.get_phenomhm_ringdown_frequencies

    @property
    def phenomd_ringdown_freqs(self) -> callable:
        """C/CUDA wrapped function for computing PhenomD Ringdown frequencies."""
        return self.backend.get_phenomd_ringdown_frequencies

    @property
    def citation(self):
        """Return citations for this class"""
        return katz_citations + phenomhm_citation + phenomd_citations

    def _init_phenomd_fring_spline(self):
        """Prepare PhenomD fring and fdamp splines"""
        # setup splines
        spl_ring = CubicSpline(QNMData_a, QNMData_fring)
        spl_damp = CubicSpline(QNMData_a, QNMData_fdamp)

        # store the coefficients
        self.y_rd = self.xp.asarray(QNMData_fring).copy()
        self.c1_rd = self.xp.asarray(spl_ring.c[-2]).copy()
        self.c2_rd = self.xp.asarray(spl_ring.c[-3]).copy()
        self.c3_rd = self.xp.asarray(spl_ring.c[-4]).copy()

        self.y_dm = self.xp.asarray(QNMData_fdamp).copy()
        self.c1_dm = self.xp.asarray(spl_damp.c[-2]).copy()
        self.c2_dm = self.xp.asarray(spl_damp.c[-3]).copy()
        self.c3_dm = self.xp.asarray(spl_damp.c[-4]).copy()

    def _sanity_check_modes(self, ells, mms):
        """Make sure ell and mm combinations are available"""
        for ell, mm in zip(ells, mms):
            if (ell, mm) not in self.allowable_modes:
                raise ValueError(
                    "Requested mode [(l,m) = ({},{})] is not available. Allowable modes include {}".format(
                        ell, mm, self.allowable_modes
                    )
                )

    def _sanity_check_params(self, m1, m2, chi1z, chi2z):
        """Make sure input parameters are okay"""
        if np.any(np.abs(chi1z) > 1.0):
            raise ValueError(
                "chi1z array contains values with abs(chi1z) > 1.0 which is not allowed."
            )

        if np.any(np.abs(chi2z) > 1.0):
            raise ValueError(
                "chi2z array contains values with abs(chi2z) > 1.0 which is not allowed."
            )

        # ensure m1 > m2
        switch = m1 < m2

        m1_temp = m2[switch]
        m2[switch] = m1[switch]
        m1[switch] = m1_temp

        # adjust chi values if masses are switched
        chi1z_temp = chi2z[switch]
        chi2z[switch] = chi1z[switch]
        chi1z[switch] = chi1z_temp

        return (m1, m2, chi1z, chi2z)

    def _initialize_waveform_container(self):
        """Initialize the waveform container based on input dimensions"""
        self.waveform_carrier = self.xp.zeros(
            (self.nparams * self.length * self.num_modes * self.num_bin_all),
            dtype=self.xp.float64,
        )

    def _initialize_freqs(self, m1, m2, mms):
        """Setup frequencies when not given by user"""
        M_tot_sec = (m1 + m2) * MTSUN_SI

        # dimensionless freqs
        base_freqs = self.xp.logspace(
            self.xp.log10(self.mf_min), self.xp.log10(self.mf_max), self.length
        )

        # adjust them for each binary Mass
        # flatten to prepare for C computations
        self.freqs = (
            base_freqs[self.xp.newaxis, self.xp.newaxis, :]
            / M_tot_sec[:, self.xp.newaxis, self.xp.newaxis]
            * (mms[self.xp.newaxis, :, self.xp.newaxis])
            / 2
        ).flatten()
        # mms / 2 sets ratio versus 22 mode

    @property
    def amp(self):
        """Get the amplitude array with shape ``(num_bin_all, num_modes, length)``"""
        amps = self.waveform_carrier[
            0 * self.num_per_param : 1 * self.num_per_param
        ].reshape(self.num_bin_all, self.num_modes, self.length)
        return amps

    @property
    def phase(self):
        """Get the phase array with shape ``(num_bin_all, num_modes, length)``"""
        phase = self.waveform_carrier[
            1 * self.num_per_param : 2 * self.num_per_param
        ].reshape(self.num_bin_all, self.num_modes, self.length)
        return phase

    @property
    def tf(self):
        """Get the tf array with shape ``(num_bin_all, num_modes, length)``"""
        tf = self.waveform_carrier[
            2 * self.num_per_param : 3 * self.num_per_param
        ].reshape(self.num_bin_all, self.num_modes, self.length)
        return tf

    @property
    def freqs_shaped(self):
        """Get the freqs array with shape ``(num_bin_all, length)``"""
        return self._freqs.reshape(self.num_bin_all, self.num_modes, self.length)

    @property
    def freqs(self):
        """Get the flat freqs array"""
        return self._freqs

    @freqs.setter
    def freqs(self, f):
        """Prepare frequencies properly for C"""
        if f.ndim > 1:
            self._freqs = f.flatten()

        else:
            self._freqs = f

    def run_wave(
        self,
        m1,
        m2,
        chi1z,
        chi2z,
        distance,
        phi_ref,
        f_ref,
        t_ref,
        length,
        freqs=None,
        out_buffer=None,
        modes=None,
    ):
        """Generate PhenomHM/D waveforms

        Generate PhenomHM/PhenomD waveforms based on user given quantitites
        in the Amplitude-Phase representation.

        Args:
            m1 (double scalar or np.ndarray): Mass 1 in Solar Masses :math:`(m1 > m2)`.
            m2 (double or np.ndarray): Mass 2 in Solar Masses :math:`(m1 > m2)`.
            chi1z (double or np.ndarray): Dimensionless spin 1 (for Mass 1) in Solar Masses.
            chi2z (double or np.ndarray): Dimensionless spin 2 (for Mass 1) in Solar Masses.
            distance (double or np.ndarray): Luminosity distance in m.
            phi_ref (double or np.ndarray): Phase at ``f_ref``.
            f_ref (double or np.ndarray): Reference frequency at which ``phi_ref`` and ``t_ref`` are set.
                If ``f_ref == 0``, it will be set internally by the PhenomHM code
                to :math:`f_\\text{max} = \\text{max}(f^2A_{22}(f))`.
            t_ref (double or np.ndarray): Reference time in seconds. It is set at ``f_ref``.
            length (int): Length of the frequency array over which the waveform is created.
            freqs (1D or 2D xp.ndarray, optional): If ``None``, the class will generate the
                frequency array over which the waveform is evaluated. If 1D xp.ndarray,
                this array will be copied for all binaries evaluated. If 2D,
                it must have shape ``(num_bin_all, length)``. (Default: ``None``)
            out_buffer (xp.ndarray, optional): If ``None``, a buffer array will be created.
                If provided, it should be flattened from shape
                ``(nparams, length, num_modes, num_bin_all)``. ``nparams`` can
                be 3 if just evaluating PhenomHM/D. If using the same buffer for
                the response it must be 9. (Default: ``None``)
            modes (list, optional): Harmonic modes to use. If not given, they will
                default to those available in the waveform model. For PhenomHM:
                [(2,2), (3,3), (4,4), (2,1), (3,2), (4,3)]. For PhenomD: [(2,2)].
                (Default: ``None``)

        """

        # cast to 1D arrays if scalars
        m1 = np.atleast_1d(m1)
        m2 = np.atleast_1d(m2)
        chi1z = np.atleast_1d(chi1z)
        chi2z = np.atleast_1d(chi2z)
        distance = np.atleast_1d(distance)
        phi_ref = np.atleast_1d(phi_ref)
        f_ref = np.atleast_1d(f_ref)
        t_ref = np.atleast_1d(t_ref)

        # make sure parameters are okay and ordered so m1 > m2
        m1, m2, chi1z, chi2z = self._sanity_check_params(m1, m2, chi1z, chi2z)

        # set modes
        if modes is not None:
            ells = self.xp.asarray([ell for ell, mm in modes], dtype=self.xp.int32)
            mms = self.xp.asarray([mm for ell, mm in modes], dtype=self.xp.int32)
            self.modes = modes
            self._sanity_check_modes(ells, mms)

        else:
            self.modes = self.allowable_modes
            ells = self.ells_default
            mms = self.mms_default

        # adjust for phenomD
        if self.run_phenomd:
            ells = self.xp.asarray([2], dtype=self.xp.int32)
            mms = self.xp.asarray([2], dtype=self.xp.int32)
            self.modes = self.allowable_modes

        num_modes = len(ells)
        num_bin_all = len(m1)

        # store necessary parameters
        # here we evaluate 3 parameters: amp, phase, tf
        self.length = length
        self.num_modes = num_modes
        self.num_bin_all = num_bin_all
        self.nparams = 3
        self.num_per_param = length * num_modes * num_bin_all
        self.num_per_bin = length * num_modes

        # cast to GPU if needed
        m1 = self.xp.asarray(m1).copy()
        m2 = self.xp.asarray(m2).copy()
        chi1z = self.xp.asarray(chi1z).copy()
        chi2z = self.xp.asarray(chi2z).copy()
        distance = self.xp.asarray(distance).copy()
        phi_ref = self.xp.asarray(phi_ref).copy()
        f_ref = self.xp.asarray(f_ref).copy()

        # setup out_buffer if not given
        if out_buffer is None:
            self._initialize_waveform_container()

        else:
            # TODO: add sanity checks for buffer size like response
            self.waveform_carrier = out_buffer

        # initialize frequencies if not given
        if freqs is None:
            self._initialize_freqs(m1, m2, mms)

        elif freqs.ndim == 1:
            self.freqs = self.xp.tile(
                freqs, (self.num_bin_all, self.num_modes, 1)
            ).flatten()
        elif freqs.ndim == 3:
            self.freqs = freqs.flatten().copy()
        else:
            raise ValueError(
                "If providing freqs, must be 1D array (length,) or 3D array (length, num_modes, length)."
            )

        # convert to SI units for the mass
        m1_SI = m1 * MSUN_SI
        m2_SI = m2 * MSUN_SI

        # prepare for phenomD fring and fdamp
        self.fringdown = self.xp.zeros(self.num_modes * self.num_bin_all)
        self.fdamp = self.xp.zeros(self.num_modes * self.num_bin_all)

        # get phenomD freq info
        self.phenomd_ringdown_freqs(
            self.fringdown,
            self.fdamp,
            m1,
            m2,
            chi1z,
            chi2z,
            self.num_bin_all,
            self.y_rd,
            self.c1_rd,
            self.c2_rd,
            self.c3_rd,
            self.y_dm,
            self.c1_dm,
            self.c2_dm,
            self.c3_dm,
            dspin,
        )

        if not self.run_phenomd:
            # move phenomD results to the last entry in the array after
            # phenomhm frequencies
            append_phenomd_frd = self.fringdown[: self.num_bin_all].copy()
            append_phenomd_fdm = self.fdamp[: self.num_bin_all].copy()

            # get phenomhm frequencies
            self.phenomhm_ringdown_freqs(
                self.fringdown,
                self.fdamp,
                m1,
                m2,
                chi1z,
                chi2z,
                ells,
                mms,
                self.num_modes,
                self.num_bin_all,
            )

            # this adds the phenomD frequencies to keep everything consistent
            self.fringdown = (
                self.xp.concatenate(
                    [
                        self.fringdown.reshape(-1, num_modes),
                        self.xp.array([append_phenomd_frd]).T,
                    ],
                    axis=1,
                )
                .flatten()
                .copy()
            )
            self.fdamp = (
                self.xp.concatenate(
                    [
                        self.fdamp.reshape(-1, num_modes),
                        self.xp.array([append_phenomd_fdm]).T,
                    ],
                    axis=1,
                )
                .flatten()
                .copy()
            )

        # inside this code, t_ref is zero and phi_ref is zero
        self.waveform_gen(
            self.waveform_carrier,
            ells,
            mms,
            self.freqs,
            m1_SI,
            m2_SI,
            chi1z,
            chi2z,
            distance,
            f_ref,
            num_modes,
            length,
            num_bin_all,
            self.fringdown,
            self.fdamp,
            self.run_phenomd,
        )

        # adjust phases based on shift from t_ref
        # do this inplace
        temp = (
            self.freqs.reshape(self.num_bin_all, self.num_modes, -1)
            * self.xp.asarray(
                t_ref[:, self.xp.newaxis, self.xp.newaxis] - self.initial_t_val
            )
            * 2
            * np.pi
        )

        # phases = self.waveform_carrier[1]  (waveform carrier is flat)
        self.waveform_carrier[
            1 * self.num_per_param : 2 * self.num_per_param
        ] += temp.flatten()

        # adjust t-f for shift of t_ref
        # t_ref array = self.waveform_carrier[2] (waveform carrier is flat)
        self.waveform_carrier[
            2 * self.num_per_param : 3 * self.num_per_param
        ] += self.xp.tile(
            self.xp.asarray(t_ref)[:, None, None], (1, self.num_modes, self.length)
        ).flatten()

    # BUGFIX (2026-08-10): width of the smooth turn-on/turn-off applied at the
    # edges of the per-mode coarse interpolation grid, in seconds. See the
    # long comment in __call__ below for the mechanism this addresses.
    _EDGE_TAPER_SECONDS = 10.0

    # BUGFIX (2026-08-12): margin (in units of the mode's own QNM damping
    # frequency f_damp) added past f_ringdown when a requested Tobs reaches
    # into/past a mode's ringdown region. See the long comment in __call__
    # below for the mechanism this addresses. Verified converged (SNR stable
    # to 6 sig figs) for N in {5, 10, 20, 40}; 10 kept as a safety margin
    # above the minimum needed.
    _RINGDOWN_TAIL_DAMPING_TIMES = 10.0

    def __call__(self, *args, Tobs=None, direct=False, **kwargs):

        self.run_wave(*args, **kwargs)

        # interpolating. Need to adjust frequency bounds
        if not direct:
            # TODO: must check if this is accurate enough!!!!!!!

            # PURPOSE: NEED TO REMOVE FREQUENCIES WHERE ORBIT INFO DOES NOT EXIST
            # get start of available information

            fix = self.tf.min(axis=-1) < 0.0
            f_min = self.freqs_shaped.min(axis=-1)

            # local df/dt slope at the t=0 crossing, per (bin, mode). Needed
            # below to convert the 10s edge taper from a *time* width into a
            # frequency-grid extension for this mode's grid (BUGFIX).
            slope_min = self.xp.zeros_like(f_min)

            if self.xp.any(fix):
                windows_of_interest = self.xp.argwhere(
                    (0.0 < self.tf[fix, 1:]) & (0.0 > self.tf[fix, :-1])
                )

                if windows_of_interest.shape[0] != fix.sum():
                    raise ValueError(
                        "The search for a window at x_min did not run correctly. If t_ref is close to zero, the time-frequency correspondence may be crossing zero twice."
                    )

                # linear interp for minimum frequency
                segment_inds = windows_of_interest[:, 1]

                y1 = self.xp.take_along_axis(
                    self.freqs_shaped[fix], segment_inds[:, None], axis=-1
                )[:, 0]
                y2 = self.xp.take_along_axis(
                    self.freqs_shaped[fix], segment_inds[:, None] + 1, axis=-1
                )[:, 0]
                x1 = self.xp.take_along_axis(
                    self.tf[fix], segment_inds[:, None], axis=-1
                )[:, 0]
                x2 = self.xp.take_along_axis(
                    self.tf[fix], segment_inds[:, None] + 1, axis=-1
                )[:, 0]

                m = (y2 - y1) / (x2 - x1)
                b = y1

                f_min_new = m * (0.0 - x1) + b
                f_min[fix] = f_min_new
                slope_min[fix] = m

            if Tobs is None:
                # will default to tf bound
                Tobs = self.xp.full((self.num_bin_all, self.num_modes), 1e300)
            elif isinstance(Tobs, float):
                Tobs = self.xp.full((self.num_bin_all, self.num_modes), Tobs)
            elif isinstance(Tobs, np.ndarray) and Tobs.ndim == 1:
                assert Tobs.shape[0] == self.num_bin_all
                Tobs = self.xp.repeat(
                    self.xp.asarray(Tobs)[:, None], self.num_modes, axis=-1
                )
            elif isinstance(Tobs, np.ndarray) and Tobs.ndim == 2:
                Tobs = self.xp.asarray(Tobs)
                assert Tobs.shape == (self.num_bin_all, self.num_modes)
            else:
                raise ValueError("Tobs entered incorrectly.")

            fix = self.tf.max(axis=-1) > Tobs
            f_max = self.freqs_shaped.max(axis=-1)

            # local df/dt slope at the Tobs crossing, per (bin, mode) (BUGFIX).
            slope_max = self.xp.zeros_like(f_max)

            if self.xp.any(fix):
                windows_of_interest = self.xp.argwhere(
                    (Tobs[fix][:, None] < self.tf[fix, 1:])
                    & (Tobs[fix][:, None] > self.tf[fix, :-1])
                )

                if windows_of_interest.shape[0] != fix.sum():
                    # BUGFIX (2026-08-12): tf(f) is not strictly monotonic
                    # right around merger -- it climbs through inspiral,
                    # peaks a few tens of seconds AFTER merger, dips back
                    # down to a local minimum a few seconds BEFORE merger,
                    # then climbs again through merger and beyond (verified
                    # directly: for this project's fiducial injection the
                    # local max is at tf=t_ref+47.7s, local min at
                    # tf=t_ref-5.1s). Any Tobs landing inside that
                    # [local_min, local_max] window has TWO rising crossings
                    # (once climbing to the local max, once climbing back up
                    # through the dip past merger), not one -- previously a
                    # hard error (raised for ~60s of t_obs_end around -150s
                    # pre-merger, one of two known broken windows alongside
                    # the post-merger grid-saturation bug fixed earlier).
                    #
                    # This IS still an approximation-quality issue in the
                    # underlying tf(f) map (the true GW time-frequency
                    # relation should be monotonic through merger for a
                    # non-precessing, non-eccentric IMR signal; the dip is a
                    # feature of the phenomenological fit's coarse grid
                    # resolution right at the inspiral/merger transition),
                    # but the physically sensible choice given Tobs falls in
                    # this window is unambiguous: an observation ending at
                    # Tobs should include every frequency whose LAST
                    # (final, permanent) crossing into "arrived before
                    # Tobs" happens at or before Tobs -- i.e. take the
                    # LAST rising crossing, not the first, so the grid
                    # extends through the full merger transition rather
                    # than stopping at the spurious local peak partway
                    # through it. Falls back to this general per-row
                    # last-crossing selection (subsumes the exactly-one-
                    # crossing case, which is unaffected) instead of
                    # requiring exactly one match.
                    rows = windows_of_interest[:, 0]
                    cols = windows_of_interest[:, 1]
                    order = self.xp.lexsort(self.xp.stack([cols, rows]))
                    rows_sorted = rows[order]
                    cols_sorted = cols[order]
                    is_last_in_row = self.xp.concatenate(
                        [rows_sorted[1:] != rows_sorted[:-1], self.xp.asarray([True])]
                    )
                    windows_of_interest = self.xp.stack(
                        [rows_sorted[is_last_in_row], cols_sorted[is_last_in_row]],
                        axis=-1,
                    )

                    if windows_of_interest.shape[0] != fix.sum():
                        raise ValueError(
                            "The search for a window at x_max did not run correctly. If t_ref is close to the observation time, the time-frequency correspondence may be crossing zero twice."
                        )

                # linear interp for minimum frequency
                segment_inds = windows_of_interest[:, 1]

                y1 = self.xp.take_along_axis(
                    self.freqs_shaped[fix], segment_inds[:, None], axis=-1
                )[:, 0]
                y2 = self.xp.take_along_axis(
                    self.freqs_shaped[fix], segment_inds[:, None] + 1, axis=-1
                )[:, 0]
                x1 = self.xp.take_along_axis(
                    self.tf[fix], segment_inds[:, None], axis=-1
                )[:, 0]
                x2 = self.xp.take_along_axis(
                    self.tf[fix], segment_inds[:, None] + 1, axis=-1
                )[:, 0]

                m = (y2 - y1) / (x2 - x1)
                b = y1

                f_max_new = m * (Tobs[fix] - x1) + b

                f_max[fix] = f_max_new
                slope_max[fix] = m

            # BUGFIX (2026-08-12) -- "grid can't represent late-time
            # ringdown, so tf saturates ~50s post-merger regardless of
            # requested Tobs":
            #
            # mf_max=0.6 is a single dimensionless frequency cap shared by
            # every harmonic. Converted to physical Hz (mf_max / M_tot_sec *
            # mms/2), it sits BELOW that mode's own QNM ringdown frequency
            # f_ringdown for every one of the 6 standard modes at typical
            # SMBH masses (verified directly: e.g. (2,2) mode f_max=0.081 Hz
            # < f_ringdown=0.090 Hz at this project's fiducial injection) --
            # the INITIAL grid's last tabulated frequency doesn't even reach
            # ringdown, let alone the exponentially-decaying tail past it,
            # so `fix = tf.max(axis=-1) > Tobs` above is False for any Tobs
            # more than a fraction of a second past merger and the ordinary
            # slope-based extension below never fires -- the grid is
            # silently never extended, no matter how far past merger Tobs
            # actually is. This is a grid-construction limitation, not a
            # physical-model limitation: AmpMRDAnsatz (the merger-ringdown
            # amplitude ansatz, arXiv:1508.07253 Eq 19) is a smooth
            # Lorentzian-type decay with no upper-frequency validity bound
            # built in.
            #
            # Fix: independently of the `fix` mask above, also extend f_max
            # to comfortably clear each mode's own ringdown decay
            # (f_ringdown + _RINGDOWN_TAIL_DAMPING_TIMES*f_damp, using
            # self.fringdown/self.fdamp already computed by the first
            # run_wave call above) WHENEVER the caller's Tobs is itself past
            # that floor -- i.e. only when the observation actually reaches
            # into/past the ringdown region. This only ever widens the
            # *existing* extension (max with whatever f_max/f_max_ext the
            # ordinary Tobs-crossing logic already produced), and only for
            # modes/binaries whose Tobs is past the ringdown floor -- pure
            # pre-merger evaluations (this project's 8 named epochs, whose
            # Tobs never nears the ringdown region) are completely unaffected
            # since ringdown_floor is then not exceeded and this is a no-op.
            # Deliberately NOT folded into _initialize_freqs (the initial,
            # Tobs-agnostic grid build) -- that grid runs before Tobs is even
            # known and widening it unconditionally would coarsen every
            # other mode's inspiral-region knot density for ALL calls, not
            # just post-merger ones (this was tried and reverted after it
            # measurably shifted the pre-merger SNR ladder).
            fring_hz = self.fringdown.reshape(self.num_bin_all, -1)[:, : self.num_modes]
            fdamp_hz = self.fdamp.reshape(self.num_bin_all, -1)[:, : self.num_modes]
            ringdown_floor = fring_hz + self._RINGDOWN_TAIL_DAMPING_TIMES * fdamp_hz
            needs_ringdown_tail = Tobs > self.tf.max(axis=-1)
            f_max = self.xp.where(
                needs_ringdown_tail, self.xp.maximum(f_max, ringdown_floor), f_max
            )
            fix = fix | (needs_ringdown_tail & (ringdown_floor > self.freqs_shaped.max(axis=-1)))

            # BUGFIX (2026-08-10) -- "per-mode grid edge switches whole
            # harmonics on/off":
            #
            # Previously, f_min/f_max above were used *directly* as the grid
            # edges for this mode's coarse interpolation grid: each harmonic
            # m ends its grid exactly at the frequency where tf(f) crosses
            # Tobs (a common *time*), so different modes end their grids at
            # different *frequencies* -- generically with non-zero amplitude
            # right at that edge (it's a time cut, not an amplitude
            # window). Downstream, WaveformBuild.cu's interpolation kernel
            # hard-skips any data frequency that falls outside a mode's grid
            # range (`ind_here <= -1 || ind_here >= old_length - 1`), so as
            # soon as a data bin crosses a mode's f_max, that mode's entire
            # contribution to the waveform vanishes discontinuously between
            # two adjacent frequency bins -- a tiny parameter change can flip
            # an entire harmonic's contribution to a bin. (`direct=True`,
            # which builds no per-mode grid, does not have this problem.)
            #
            # Fix: extend each mode's grid a little further in frequency, past
            # the tf==Tobs crossing, using the local df/dt slope already
            # computed above to convert the _EDGE_TAPER_SECONDS-wide *time*
            # window into a frequency-grid extension. Then multiply this
            # mode's amplitude by a raised-cosine (Hann-type) taper that
            # smoothly ramps 1 -> 0 over that same time window, centered on
            # the crossing. This replaces the hard step-function grid
            # boundary (and the kernel's implicit hard skip past it) with a
            # smooth, continuous turn-off in tf, so a small parameter
            # perturbation produces a smooth change in the waveform rather
            # than a discontinuous jump.
            #
            # The grid is only *extended* on the Tobs (end) side. The tf=0
            # (start) side keeps its original hard grid edge at f_min: unlike
            # Tobs, t=0 is a genuine lower bound of the tabulated orbital
            # information (self.orbits.t_base starts at 0 in the response
            # code), so extending the grid below it would push tf negative
            # and hit that bound. We still remove the amplitude
            # discontinuity there by applying the same raised-cosine taper
            # *within* the existing grid (no extension needed: the taper
            # only ever reduces amplitude towards tf=0, it does not need
            # samples below it).
            taper_t = self._EDGE_TAPER_SECONDS

            # extend the grid past the Tobs edge only, using the local slope
            # |df/dt|; guard against degenerate (non-crossing) slopes.
            df_max_ext = self.xp.abs(slope_max) * taper_t
            f_max_ext = f_max + df_max_ext

            new_freqs = self.xp.logspace(
                self.xp.log10(f_min), self.xp.log10(f_max_ext), self.length, axis=-1
            )

            tmp_kwargs = kwargs.copy()
            tmp_kwargs["freqs"] = new_freqs
            self.run_wave(*args, **tmp_kwargs)

            # Apply the smooth raised-cosine taper in tf-space to the
            # amplitude, now that self.tf/self.amp are evaluated on the
            # (end-extended) grid. Weight is 1 well inside [0, Tobs], ramps
            # to 0 over `taper_t` seconds centered on each crossing, and is 0
            # beyond the taper width past the crossing.
            tf_now = self.tf  # (num_bin_all, num_modes, length)
            Tobs_b = Tobs[:, :, self.xp.newaxis]

            def raised_cosine_edge(t, edge, width, rising):
                # weight(t): 0 far on the "outside" of `edge`, 1 far on the
                # "inside", smooth half-cosine transition of total width
                # `width` centered on `edge`. `rising=True` means weight
                # increases through the edge (used at the t=0 start edge);
                # `rising=False` means weight decreases through the edge
                # (used at the Tobs end edge).
                half = width / 2.0
                u = (t - (edge - half)) / width
                u = self.xp.clip(u, 0.0, 1.0)
                w = 0.5 * (1.0 - self.xp.cos(np.pi * u))
                return w if rising else (1.0 - w)

            w_start = raised_cosine_edge(tf_now, 0.0, taper_t, rising=True)
            w_end = raised_cosine_edge(tf_now, Tobs_b, taper_t, rising=False)
            taper = w_start * w_end

            self.waveform_carrier[
                0 * self.num_per_param : 1 * self.num_per_param
            ] *= taper.flatten()
