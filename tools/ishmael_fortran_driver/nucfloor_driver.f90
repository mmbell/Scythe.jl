! nucfloor_driver.f90
!
! Fortran reference for the END STATE of freshly nucleated ice whose characteristic axis
! is BELOW the 2 micron floor (DeMott and homogeneous-freezing nuclei at M_MIN, Hallett-
! Mossop 5 micron splinters, ...), as module_mp_jensen_ishmael.F produces it in an EMPTY
! species:
!
!   * the nucleation block (lines 2264-2389) re-derives the axis from the species mass at
!     the blended density (rhobar = RHOI for a pure nucleus population) with NO lower
!     floor (line 2363: ani = ((qi gammnu)/(rhobar ni alphv gamma_tab))**(1/betam), at
!     deltastr = 1), then calls var_check (line 2387);
!   * the NEXT step's host loop (lines 1044-1073) reads the stored moments back with the
!     2 micron axis floor and calls var_check again.
!
! Both var_check calls are made here, at native single precision, with the stored moments
! carried from the first into the second exactly as the host loop reads them. Built and run
! by run_nucfloor.sh against the same public-list-patched module copy as ref_driver.f90.

program nucfloor_driver
  use module_mp_jensen_ishmael
  implicit none

  real, parameter :: PI    = 3.14159265
  real, parameter :: NU    = 4.0
  real, parameter :: ao    = 0.1e-6
  real, parameter :: RHOI  = 920.0

  integer, parameter :: NN = 4, NM = 5
  real, dimension(NN) :: nums = (/ 1.0e2, 1.0e3, 1.0e5, 1.0e7 /)
  ! per-crystal mass in units of M_MIN = (4/3) pi RHOI (2 um)^3: the DeMott/homogeneous
  ! nucleus, the 5 um Hallett-Mossop splinter (15.625), two more sub-floor masses, and one
  ! a hair under the floor crystal (120 M_MIN at nu = 4)
  real, dimension(NM) :: mfac = (/ 1.0, 15.625, 40.0, 100.0, 119.0 /)

  real :: gammnu, fourthirdspi, mmin
  real :: qidum, dsdum, ani, cni, rbdum, nidum, aidum, cidum
  real :: rni, alphstr, alphv, betam
  integer :: i, j

  gammnu       = gamma(NU)
  fourthirdspi = 4./3.*PI
  mmin         = fourthirdspi*RHOI*(2.e-6)**3

  call jensen_ishmael_init(0)

  print *, '=== ISHMAEL sub-floor nucleus end state (Scythe.jl nuc-fortran) ==='
  print *, 'M_MIN ='
  write(*,'(ES16.8)') mmin
  print *, 'columns: N, m/M_MIN, ani_in | call 1 (nucleation block): rbdum, nidum, ani, rni |', &
           ' call 2 (next host loop): rbdum, nidum, ani, rni'
  do i = 1, NN
     do j = 1, NM
        nidum = nums(i)
        qidum = nidum*mfac(j)*mmin
        dsdum = 1.0
        ! line 2363 at rhobar = RHOI, deltastr = 1 (alphstr = 1, betam = 3)
        alphstr = ao**(1.-dsdum)
        alphv   = fourthirdspi*alphstr
        betam   = 2.+dsdum
        ani = ((qidum*gammnu)/(RHOI*nidum*alphv*gamma(NU+2.+dsdum)))**(1./betam)
        cni = ao**(1.-dsdum)*ani**dsdum
        aidum = ani**2*cni*nidum
        cidum = cni**2*ani*nidum
        rbdum = RHOI
        write(*,'(3ES16.8)', advance='no') nums(i), mfac(j), ani
        call var_check(NU, ao, fourthirdspi, gammnu, qidum, dsdum, ani, cni, &
             rni, rbdum, nidum, aidum, cidum, alphstr, alphv, betam)
        write(*,'(4ES16.8)', advance='no') rbdum, nidum, ani, rni
        ! next step's host loop (lines 1044-1073) on the stored (qi, ni, ai, ci)
        nidum = max(nidum, 1.25e-7)
        ani = max((((aidum**2)/(cidum*nidum))**0.333333333333), 2.e-6)
        cni = max((((cidum**2)/(aidum*nidum))**0.333333333333), 2.e-6)
        if (aidum.lt.1.e-12.or.cidum.lt.1.e-12) then
           aidum = min(aidum, cidum)
           cidum = aidum
           ani = (aidum/nidum)**0.3333333333
           cni = (cidum/nidum)**0.3333333333
        endif
        if (ani.lt.2.e-6.or.cni.lt.2.e-6) then
           ani = 2.e-6
           cni = 2.e-6
        endif
        cidum = cni**2*ani*nidum
        aidum = ani**2*cni*nidum
        dsdum = (log(cni)-log(ao))/(log(ani)-log(ao))
        call var_check(NU, ao, fourthirdspi, gammnu, qidum, dsdum, ani, cni, &
             rni, rbdum, nidum, aidum, cidum, alphstr, alphv, betam)
        write(*,'(4ES16.8)') rbdum, nidum, ani, rni
     enddo
  enddo
end program nucfloor_driver
